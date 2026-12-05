/*
  KalmanAccelTest.ino - bench test of a Kalman filter that removes gravity from the
  Conqueror's MPU6050 accelerometer, leaving only the robot's own acceleration.

  Flash this to the UNO in place of RoboGym.ino. Ten times a second it prints the raw
  accelerometer, the filter's gravity estimate and their difference (the linear
  acceleration), all in mm/s^2, sensor axes. With the motors stopped, linear x, y and z
  should all read 0 (within the noise, ~+-20 mm/s^2), whatever the robot's tilt.

  How to use
    1. Shield's Upload-Cam switch on "Upload", USB cable in, board "Arduino Uno", upload.
    2. Tools > Serial Monitor at 115200 baud. Keep the robot still for the first second:
       it measures the gyro bias and the starting gravity vector.
    3. Put the robot on the floor and send commands. Each drive runs 1 s, then stops.
       While it drives, linear x shows the push forward/back, and gravity stays where it
       was. Once it has stopped and settled, linear goes back to 0.
    4. When done, re-flash arduino/RoboGym/RoboGym.ino and set the switch back to "Cam".

  Send in the Serial Monitor
    w / s   drive forward / backward for 1 s     a / d   spin left / right for 1 s
    x       stop now                              + / -   PWM up / down by 25 (start 150)
    c       recalibrate the gyro bias (keep it still)   r   restart the filter

  How the filter works
    The state is g, the gravity vector as the accelerometer sees it (the reading at
    rest: "up", ~9807 mm/s^2), in sensor axes. Gravity is fixed in the world, so when the
    robot turns by the angle w*dt (gyro rates w), g turns the other way in sensor axes:

      predict   g <- R g,   R = rotation by -|w| dt about w / |w|   (3x3, Rodrigues)
                P <- R P R^T + Q
      update    z = accelerometer reading,  K = P (P + M)^-1
                g <- g + K (z - g),  P <- (I - K) P
      output    linear = z - g

    The measurement noise M says how far the accelerometer may be from gravity alone.
    While the PWM is 0 and the robot has settled (STILL_SETTLE_MS), it is the sensor
    noise: the reading is gravity, and g locks onto it within ~0.5 s - so linear reads 0,
    the sensor's own offset included. While driving, the robot's acceleration and the
    track vibration make the reading unreliable, so M is large and g follows the gyro.
    P, Q and M are multiples of the identity, and a rotation keeps them so (R s I R^T =
    s I), so the filter keeps them as single numbers and K is a scalar gain.

  The motors only run on battery power, with the shield switched on.
*/

#include <Arduino.h>
#include <Wire.h>

// ------------------------------------------------------------------ hardware (as RoboGym.ino)
#define MOTOR_DRIVER_TB6612 1   // shield V1.1 (most kits since 2022)
#define MOTOR_DRIVER_DRV8835 2  // shield V1.0
#define MOTOR_DRIVER MOTOR_DRIVER_TB6612  // <-- match the driver chip on your shield
#define INVERT_LEFT_MOTOR 0
#define INVERT_RIGHT_MOTOR 0

#if MOTOR_DRIVER == MOTOR_DRIVER_TB6612
const uint8_t PIN_PWM_RIGHT = 5, PIN_PWM_LEFT = 6, PIN_DIR_RIGHT = 7, PIN_DIR_LEFT = 8;
#define HAS_STBY 1
const uint8_t PIN_STBY = 3;
const uint8_t FORWARD_LEVEL_RIGHT = HIGH, FORWARD_LEVEL_LEFT = HIGH;
#else
const uint8_t PIN_PWM_RIGHT = 5, PIN_PWM_LEFT = 6, PIN_DIR_RIGHT = 8, PIN_DIR_LEFT = 7;
#define HAS_STBY 0
const uint8_t FORWARD_LEVEL_RIGHT = LOW, FORWARD_LEVEL_LEFT = HIGH;
#endif

const uint8_t MPU_ADDR = 0x68;
const float ACCEL_MMS2_PER_LSB = 9806.65f / 8192.0f;           // +-4 g full scale
const float GYRO_RAD_S_PER_LSB = (float)(PI / 180.0) / 65.5f;  // +-500 deg/s full scale

// ------------------------------------------------------------------ settings
const unsigned long BAUD = 115200;
const uint32_t TICK_US = 10000;          // 100 Hz filter
const uint8_t PRINT_EVERY = 10;          // ticks: a line every 0.1 s, the mean of those ticks
const uint8_t HEADER_EVERY = 20;         // lines
const uint32_t DRIVE_MS = 1000;          // each drive command runs this long
const uint32_t STILL_SETTLE_MS = 300;    // PWM 0 this long = settled: trust the accelerometer
const int16_t PWM_START = 150, PWM_STEP = 25;
const uint16_t CALIB_SAMPLES = 100;      // at boot / 'c': gyro bias and starting gravity
const int16_t CALIB_MAX_GYRO_SPREAD = 200;  // LSB; more means the robot moved

// Filter noise, in (mm/s^2)^2. Q per second; M per measurement.
const float Q_PER_S = 1600.0f;           // (40 mm/s^2)^2/s: gyro noise and bias, offset turned with g
const float M_STILL = 100.0f * 100.0f;   // settled: sensor noise and floor vibration
const float M_MOVING = 3000.0f * 3000.0f;  // driving: accelerations and track vibration
const float P_START = 50.0f * 50.0f;

// ------------------------------------------------------------------ state
float gyroBias[3] = {0, 0, 0};  // rad/s
float g[3] = {0, 0, 9806.65f};  // gravity estimate, mm/s^2, sensor axes
float P = P_START;              // its covariance, P * I
int16_t pwmLeft = 0, pwmRight = 0, pwmLevel = PWM_START;
uint32_t driveUntilMs = 0, stoppedAtMs = 0;
uint32_t lastTickUs = 0;
bool imuOk = false;
uint8_t ticks = 0, lines = 0;
float sumRaw[3], sumGrav[3], sumLin[3];

// ------------------------------------------------------------------ motors

static void writeMotor(uint8_t pinPwm, uint8_t pinDir, uint8_t forwardLevel, bool inverted, int16_t pwm) {
  bool forward = (pwm >= 0) != inverted;
  digitalWrite(pinDir, forward ? forwardLevel : (forwardLevel == HIGH ? LOW : HIGH));
  analogWrite(pinPwm, pwm >= 0 ? pwm : -pwm);
}

static void setMotors(int16_t left, int16_t right) {
  if ((left == 0 && right == 0) && (pwmLeft != 0 || pwmRight != 0)) stoppedAtMs = millis();
  pwmLeft = left;
  pwmRight = right;
#if HAS_STBY
  digitalWrite(PIN_STBY, HIGH);  // PWM 0 with standby off short-brakes: a quick, clean stop
#endif
  writeMotor(PIN_PWM_LEFT, PIN_DIR_LEFT, FORWARD_LEVEL_LEFT, INVERT_LEFT_MOTOR, left);
  writeMotor(PIN_PWM_RIGHT, PIN_DIR_RIGHT, FORWARD_LEVEL_RIGHT, INVERT_RIGHT_MOTOR, right);
}

static void drive(int16_t left, int16_t right) {
  setMotors(left, right);
  driveUntilMs = millis() + DRIVE_MS;
}

// ------------------------------------------------------------------ MPU6050

static bool mpuWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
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
  Wire.setWireTimeout(3000, true);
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

// Accel [mm/s^2] and gyro [rad/s, bias removed], sensor axes.
static bool readImu(float *accel, float *gyro, int16_t *gyroRaw) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write((uint8_t)0x3B);
  if (Wire.endTransmission() != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
  for (uint8_t i = 0; i < 3; i++) accel[i] = readWord() * ACCEL_MMS2_PER_LSB;
  readWord();  // temperature
  for (uint8_t i = 0; i < 3; i++) {
    gyroRaw[i] = readWord();
    gyro[i] = gyroRaw[i] * GYRO_RAD_S_PER_LSB - gyroBias[i];
  }
  return true;
}

// Gyro bias and the starting gravity vector, from a still period. Keeps the old values if
// the robot moved.
static bool calibrate() {
  float sumG[3] = {0, 0, 0}, sumA[3] = {0, 0, 0};
  int16_t lo[3] = {32767, 32767, 32767}, hi[3] = {-32768, -32768, -32768};
  uint16_t n = 0;
  float savedBias[3] = {gyroBias[0], gyroBias[1], gyroBias[2]};
  gyroBias[0] = gyroBias[1] = gyroBias[2] = 0;
  for (uint16_t k = 0; k < CALIB_SAMPLES; k++) {
    float a[3], w[3];
    int16_t raw[3];
    if (readImu(a, w, raw)) {
      for (uint8_t i = 0; i < 3; i++) {
        sumA[i] += a[i];
        sumG[i] += w[i];
        if (raw[i] < lo[i]) lo[i] = raw[i];
        if (raw[i] > hi[i]) hi[i] = raw[i];
      }
      n++;
    }
    delay(5);
  }
  bool still = n >= CALIB_SAMPLES / 2;
  for (uint8_t i = 0; i < 3; i++) still = still && (int32_t)hi[i] - (int32_t)lo[i] <= CALIB_MAX_GYRO_SPREAD;
  if (!still) {
    for (uint8_t i = 0; i < 3; i++) gyroBias[i] = savedBias[i];
    return false;
  }
  for (uint8_t i = 0; i < 3; i++) {
    gyroBias[i] = sumG[i] / n;
    g[i] = sumA[i] / n;
  }
  P = P_START;
  return true;
}

// ------------------------------------------------------------------ filter

// g <- R g with R the rotation by -|w| dt about w: gravity turns against the robot.
static void predict(const float *w, float dt) {
  float rate = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  float angle = rate * dt;
  if (angle > 1e-6f) {
    float k[3] = {w[0] / rate, w[1] / rate, w[2] / rate};
    float c = cos(angle), s = sin(-angle), t = 1.0f - c;
    float R[3][3] = {  // Rodrigues: R = c I + s [k]x + t k k^T
        {c + t * k[0] * k[0], t * k[0] * k[1] - s * k[2], t * k[0] * k[2] + s * k[1]},
        {t * k[1] * k[0] + s * k[2], c + t * k[1] * k[1], t * k[1] * k[2] - s * k[0]},
        {t * k[2] * k[0] - s * k[1], t * k[2] * k[1] + s * k[0], c + t * k[2] * k[2]}};
    float out[3];
    for (uint8_t i = 0; i < 3; i++) out[i] = R[i][0] * g[0] + R[i][1] * g[1] + R[i][2] * g[2];
    for (uint8_t i = 0; i < 3; i++) g[i] = out[i];
  }
  P += Q_PER_S * dt;  // R P R^T = P for P * I
}

static void update(const float *z, bool settled) {
  float K = P / (P + (settled ? M_STILL : M_MOVING));
  for (uint8_t i = 0; i < 3; i++) g[i] += K * (z[i] - g[i]);
  P *= 1.0f - K;
}

// ------------------------------------------------------------------ output

static void printHeader() {
  Serial.println(F("   t ms   PWM L    R |   raw x     y     z |  grav x     y     z |   lin x     y     z | mm/s^2"));
}

static void printLine(uint32_t nowMs, bool settled) {
  if (lines % HEADER_EVERY == 0) printHeader();
  lines++;
  char buf[128];
  long v[9];
  for (uint8_t i = 0; i < 3; i++) {
    v[i] = lround(sumRaw[i] / ticks);
    v[3 + i] = lround(sumGrav[i] / ticks);
    v[6 + i] = lround(sumLin[i] / ticks);
  }
  snprintf(buf, sizeof(buf), "%7lu %+5d %+4d | %+6ld%+6ld%+6ld | %+6ld%+6ld%+6ld | %+6ld%+6ld%+6ld | %s",
           (unsigned long)nowMs, pwmLeft, pwmRight, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8],
           settled ? "STILL" : (pwmLeft || pwmRight ? "DRIVING" : "settling"));
  Serial.println(buf);
}

static void clearSums() {
  ticks = 0;
  for (uint8_t i = 0; i < 3; i++) sumRaw[i] = sumGrav[i] = sumLin[i] = 0;
}

static void calibrateAndReport() {
  setMotors(0, 0);
  Serial.println(F("calibrating - keep the robot still..."));
  if (calibrate()) {
    char buf[96];
    snprintf(buf, sizeof(buf), "gravity %+ld %+ld %+ld mm/s^2 (|g| %ld), gyro bias set",
             lround(g[0]), lround(g[1]), lround(g[2]),
             lround(sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])));
    Serial.println(buf);
  } else {
    Serial.println(F("CALIBRATION FAILED: the robot moved. Send c to try again."));
  }
  clearSums();
  lastTickUs = micros();
}

static void handleSerial() {
  while (Serial.available() > 0) {
    int c = Serial.read();
    switch (c) {
      case 'w': drive(pwmLevel, pwmLevel); break;
      case 's': drive(-pwmLevel, -pwmLevel); break;
      case 'a': drive(-pwmLevel, pwmLevel); break;
      case 'd': drive(pwmLevel, -pwmLevel); break;
      case 'x': case ' ': setMotors(0, 0); break;
      case '+': pwmLevel = pwmLevel + PWM_STEP > 255 ? 255 : pwmLevel + PWM_STEP; Serial.print(F("PWM ")); Serial.println(pwmLevel); break;
      case '-': pwmLevel = pwmLevel < PWM_STEP ? 0 : pwmLevel - PWM_STEP; Serial.print(F("PWM ")); Serial.println(pwmLevel); break;
      case 'c': calibrateAndReport(); break;
      case 'r': P = P_START; Serial.println(F("filter restarted")); break;
      default: break;
    }
  }
}

// ------------------------------------------------------------------ main

void setup() {
  pinMode(PIN_PWM_LEFT, OUTPUT);
  pinMode(PIN_PWM_RIGHT, OUTPUT);
  pinMode(PIN_DIR_LEFT, OUTPUT);
  pinMode(PIN_DIR_RIGHT, OUTPUT);
#if HAS_STBY
  pinMode(PIN_STBY, OUTPUT);
#endif
  setMotors(0, 0);
  Serial.begin(BAUD);
  Serial.println(F("KalmanAccelTest: gravity removed from the MPU6050 accelerometer"));
  Serial.println(F("w/s forward/back 1 s, a/d spin 1 s, x stop, +/- PWM, c calibrate, r restart filter"));
  imuOk = initImu();
  if (!imuOk) {
    Serial.println(F("NO MPU6050 on I2C 0x68: check the shield's IMU board and its cable"));
    return;
  }
  calibrateAndReport();
  stoppedAtMs = millis() - STILL_SETTLE_MS;  // calibration needed it still: settled now
}

void loop() {
  if (!imuOk) return;
  handleSerial();
  uint32_t nowMs = millis();
  if ((pwmLeft != 0 || pwmRight != 0) && (int32_t)(nowMs - driveUntilMs) >= 0) setMotors(0, 0);

  uint32_t nowUs = micros();
  if ((uint32_t)(nowUs - lastTickUs) < TICK_US) return;
  float dt = (nowUs - lastTickUs) * 1e-6f;
  lastTickUs = nowUs;
  if (dt > 0.1f) dt = 0.1f;  // a stall (serial burst): don't rotate g by a huge step

  float a[3], w[3];
  int16_t raw[3];
  if (!readImu(a, w, raw)) return;
  bool settled = pwmLeft == 0 && pwmRight == 0 && (uint32_t)(nowMs - stoppedAtMs) >= STILL_SETTLE_MS;
  predict(w, dt);
  update(a, settled);

  for (uint8_t i = 0; i < 3; i++) {
    sumRaw[i] += a[i];
    sumGrav[i] += g[i];
    sumLin[i] += a[i] - g[i];
  }
  if (++ticks >= PRINT_EVERY) {
    printLine(nowMs, settled);
    clearSums();
  }
}
