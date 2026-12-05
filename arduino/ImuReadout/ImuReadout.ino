/*
  ImuReadout.ino - prints the Conqueror's MPU6050 gyro and accelerometer to serial, with
  gravity calibrated out on command, and their integrals.

  Flash this to the UNO in place of RoboGym.ino (shield's Upload-Cam switch on "Upload"),
  keep the USB cable in, and open Tools > Serial Monitor or Serial Plotter at 115200 baud.
  It samples at 200 Hz and prints a line 20 times a second, in the sensor's own axes:

    t:12.345 ax:-3 ay:5 az:-2 gx:0.01 gy:-0.02 gz:0.00 px:0.4 py:-0.1 pz:0.2 rx:0.0 ry:0.1 rz:-0.3

  t          time since the last 'z' or 'r' (power-up before them) [s]
  ax ay az   acceleration [mm/s^2], the stationary offset subtracted (raw before 'z')
  gx gy gz   rotation rate [deg/s], the stationary offset (gyro bias) subtracted
  px py pz   double integral of ax ay az since 'z' or 'r' [mm]: the displacement
  rx ry rz   integral of gx gy gz since 'z' or 'r' [deg]: the angle turned

  Send in the Serial Monitor
    z   the robot is stationary NOW: average the last second of readings, subtract that
        from then on (gravity and accelerometer offset; gyro bias), zero the integrals
        and the time.
        Keep the robot still for a second before sending it.
    r   zero the integrals and the time only

  The integrals start at 'z' (before it, gravity would run them away at once). Expect
  drift: noise and any leftover offset grow linearly in rx ry rz, and with time squared in
  px py pz - a 10 mm/s^2 error is 0.5 m after 10 s. And gravity is subtracted as it was
  at 'z': tilting the robot afterwards (even 1 deg = 170 mm/s^2) shows up in ax ay as
  acceleration. So p is good for seconds, not minutes; send z whenever the robot is still.

  The label:value format is what the Serial Plotter draws as one line per value.
  The motors are held off. Re-flash RoboGym.ino and set the switch back to "Cam" when done.
*/

#include <Arduino.h>
#include <Wire.h>

const uint8_t MPU_ADDR = 0x68;
const float ACCEL_MMS2_PER_LSB = 9806.65f / 8192.0f;  // +-4 g full scale, as RoboGym.ino
const float GYRO_DPS_PER_LSB = 1.0f / 65.5f;          // +-500 deg/s full scale, as RoboGym.ino
const uint32_t SAMPLE_US = 5000;                      // 200 Hz sampling and integration
const uint8_t BLOCK_SAMPLES = 10;                     // history in 50 ms blocks...
const uint8_t HISTORY_BLOCKS = 20;                    // ...20 of them: the last second
const uint8_t PRINT_EVERY = 10;                       // samples: 20 lines a second
const float STILL_GYRO_SPREAD_DPS = 1.0f;             // more in the last second: it moved

// Motor pins, held low (TB6612 shield V1.1; on a DRV8835 shield pin 3 is unused).
const uint8_t PIN_STBY = 3, PIN_PWM_RIGHT = 5, PIN_PWM_LEFT = 6;

bool imuOk = false;
uint32_t lastUs = 0;
uint8_t sinceBlock = 0, sincePrint = 0;

// History: sums of raw readings [LSB] per 50 ms block (ax ay az gx gy gz), as a ring.
int32_t block[6];
int32_t history[HISTORY_BLOCKS][6];
uint8_t historyNext = 0, historyCount = 0;

bool calibrated = false;
float offset[6] = {0, 0, 0, 0, 0, 0};  // subtracted from readings [mm/s^2, deg/s]
float value[6];                        // the latest reading, offset subtracted
float vel[3], pos[3], angle[3];        // integrals [mm/s, mm, deg]
uint32_t timeZeroMs = 0;               // millis() at the last 'z' or 'r': t counts from here

static bool mpuWrite(uint8_t reg, uint8_t v) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(v);
  return Wire.endTransmission() == 0;
}

static int mpuRead(uint8_t reg) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return -1;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)1) != 1) return -1;
  return Wire.read();
}

static int16_t readWord() {
  uint8_t hi = Wire.read();  // separate statements: operand evaluation order is unspecified
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

static bool initImu() {
  Wire.begin();
  Wire.setClock(400000);
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);  // never hang on a stuck bus
#endif
  int id = mpuRead(0x75);  // WHO_AM_I; clones answer with various ids
  if (id <= 0 || id == 0xFF) return false;
  mpuWrite(0x6B, 0x80);  // device reset
  delay(100);
  bool ok = mpuWrite(0x6B, 0x01)     // wake up, clock = PLL on gyro X
            && mpuWrite(0x1A, 0x04)  // DLPF ~20 Hz
            && mpuWrite(0x19, 0x00)  // 1 kHz sample rate
            && mpuWrite(0x1B, 0x08)  // gyro +-500 deg/s
            && mpuWrite(0x1C, 0x08); // accel +-4 g
  delay(50);
  return ok;
}

// One burst from ACCEL_XOUT_H (0x3B): accel xyz, temperature, gyro xyz.
static bool readImu(int16_t *raw) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write((uint8_t)0x3B);
  if (Wire.endTransmission() != 0 || Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
  for (uint8_t i = 0; i < 3; i++) raw[i] = readWord();
  readWord();  // temperature
  for (uint8_t i = 3; i < 6; i++) raw[i] = readWord();
  return true;
}

static float scale(uint8_t i) { return i < 3 ? ACCEL_MMS2_PER_LSB : GYRO_DPS_PER_LSB; }

static void resetIntegrals() {
  for (uint8_t i = 0; i < 3; i++) vel[i] = pos[i] = angle[i] = 0;
  timeZeroMs = millis();
}

// 'z': the robot is stationary, so the last second's mean is gravity + offsets.
static void calibrateStationary() {
  if (historyCount == 0) {
    Serial.println(F("# not enough readings yet: wait a moment and send z again"));
    return;
  }
  float spread = 0;  // largest spread of one gyro axis's block means: if big, it moved
  for (uint8_t i = 0; i < 6; i++) {
    int32_t sum = 0;
    for (uint8_t b = 0; b < historyCount; b++) sum += history[b][i];
    offset[i] = (float)sum / ((int32_t)historyCount * BLOCK_SAMPLES) * scale(i);
  }
  for (uint8_t i = 3; i < 6; i++) {
    float lo = 1e9f, hi = -1e9f;
    for (uint8_t b = 0; b < historyCount; b++) {
      float m = (float)history[b][i] / BLOCK_SAMPLES * GYRO_DPS_PER_LSB;
      if (m < lo) lo = m;
      if (m > hi) hi = m;
    }
    if (hi - lo > spread) spread = hi - lo;
  }
  calibrated = true;
  resetIntegrals();
  Serial.print(F("# stationary: offset ax ay az "));
  for (uint8_t i = 0; i < 3; i++) { Serial.print(offset[i], 0); Serial.print(' '); }
  Serial.print(F("mm/s^2 (|g| "));
  Serial.print(sqrt(offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]), 0);
  Serial.print(F("), gx gy gz "));
  for (uint8_t i = 3; i < 6; i++) { Serial.print(offset[i], 2); Serial.print(' '); }
  Serial.print(F("deg/s, over "));
  Serial.print(historyCount * BLOCK_SAMPLES * SAMPLE_US / 1000);
  Serial.println(F(" ms"));
  if (spread > STILL_GYRO_SPREAD_DPS)
    Serial.println(F("# WARNING: the gyro says it moved during that time - keep it still and send z again"));
}

static void handleSerial() {
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c == 'z') calibrateStationary();
    if (c == 'r') {
      resetIntegrals();
      Serial.println(F("# integrals and time zeroed"));
    }
  }
}

static void printLine() {
  uint32_t ms = millis() - timeZeroMs;  // printed as integers: a float would lose the ms after hours
  uint16_t frac = ms % 1000;
  Serial.print(F("t:"));
  Serial.print(ms / 1000);
  Serial.print(frac < 10 ? F(".00") : frac < 100 ? F(".0") : F("."));
  Serial.print(frac);
  static const char *const LABELS[12] = {" ax:", " ay:", " az:", " gx:", " gy:", " gz:",
                                         " px:", " py:", " pz:", " rx:", " ry:", " rz:"};
  for (uint8_t i = 0; i < 12; i++) {
    Serial.print(LABELS[i]);
    if (i < 3) Serial.print(lround(value[i]));
    else if (i < 6) Serial.print(value[i], 2);
    else if (i < 9) Serial.print(pos[i - 6], 1);
    else Serial.print(angle[i - 9], 1);
  }
  Serial.println();
}

void setup() {
  pinMode(PIN_STBY, OUTPUT);
  pinMode(PIN_PWM_RIGHT, OUTPUT);
  pinMode(PIN_PWM_LEFT, OUTPUT);
  digitalWrite(PIN_STBY, LOW);
  digitalWrite(PIN_PWM_RIGHT, LOW);
  digitalWrite(PIN_PWM_LEFT, LOW);
  Serial.begin(115200);
  Serial.println(F("# ImuReadout: z = robot is stationary now (calibrate out gravity, zero integrals and time), "
                   "r = zero integrals and time"));
  imuOk = initImu();
  if (!imuOk) Serial.println(F("# NO MPU6050 on I2C 0x68: check the shield's IMU board and its cable"));
  lastUs = micros();
}

void loop() {
  if (!imuOk) return;
  handleSerial();
  uint32_t now = micros();
  if (now - lastUs < SAMPLE_US) return;
  float dt = (now - lastUs) * 1e-6f;
  lastUs = now;

  int16_t raw[6];
  if (!readImu(raw)) {
    Serial.println(F("# read failed"));
    return;
  }

  for (uint8_t i = 0; i < 6; i++) {
    block[i] += raw[i];
    value[i] = raw[i] * scale(i) - offset[i];
  }
  if (++sinceBlock >= BLOCK_SAMPLES) {  // a finished 50 ms block goes into the history
    for (uint8_t i = 0; i < 6; i++) {
      history[historyNext][i] = block[i];
      block[i] = 0;
    }
    historyNext = (historyNext + 1) % HISTORY_BLOCKS;
    if (historyCount < HISTORY_BLOCKS) historyCount++;
    sinceBlock = 0;
  }

  if (calibrated) {
    for (uint8_t i = 0; i < 3; i++) {
      pos[i] += vel[i] * dt + 0.5f * value[i] * dt * dt;  // constant acceleration over the sample
      vel[i] += value[i] * dt;
      angle[i] += value[3 + i] * dt;
    }
  }

  if (++sincePrint >= PRINT_EVERY) {
    printLine();
    sincePrint = 0;
  }
}
