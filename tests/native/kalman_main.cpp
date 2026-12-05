// Runs arduino/KalmanAccelTest/KalmanAccelTest.ino as a normal program for tests, against a
// simulated MPU6050 on a simulated robot, on a simulated clock (instant and repeatable).
//
//   kalman_native [commands] [seconds] [tilt]
//
// Commands: "<time s>:<characters>" separated by ';', e.g. "2:w;5:a" sends "w" at 2 s and
// "a" at 5 s to the sketch's Serial. Runs 4 simulated seconds unless told otherwise.
// tilt: "level" or "slope" (default: the robot stands on a 6 deg slope, rolled 4 deg).
//
// The robot: gravity in sensor axes from its tilt; the accelerometer adds a fixed offset
// and noise, the gyro a bias and noise. Driving (PWM pins 5/6, direction pins 7/8) speeds
// the tracks up and down with a 0.08 s lag (RoboGym's default time_constant): the forward
// speed change is acceleration along sensor x, the body pitches back ~1 deg per m/s^2 of
// it (seen by gyro y), and the tracks shake the accelerometer. Spinning turns the body about its own z axis, which on a slope turns
// gravity in sensor axes. Each line on stderr: "TRUTH <ms> <linear x y z mm/s^2>".
#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void setup();
void loop();

HardwareSerial Serial;
TwoWire Wire;
uint8_t PCICR = 0;  // declared by the shim for RoboGym.ino
uint8_t PCMSK0 = 0;

static uint64_t nowUs = 0;
static uint64_t simUs = 0;  // physics advanced up to here

// ---------------------------------------------------------------- serial input schedule
struct Command { double t; char text[16]; };
static Command commands[16];
static int nCommands = 0;
static char inbox[64];
static size_t inboxPos = 0, inboxLen = 0;

static void deliverDue() {
  for (int i = 0; i < nCommands; i++) {
    if (commands[i].text[0] && nowUs >= (uint64_t)(commands[i].t * 1e6)) {
      size_t n = strlen(commands[i].text);
      memcpy(inbox + inboxLen, commands[i].text, n);
      inboxLen += n;
      commands[i].text[0] = 0;
    }
  }
}

// ---------------------------------------------------------------- the robot
static const double G = 9806.65;  // mm/s^2
static double up[3];              // gravity reaction ("up") in sensor axes, mm/s^2
static const double OFFSET[3] = {150.0, -100.0, 250.0};       // accelerometer offset, mm/s^2
static const double GYRO_BIAS[3] = {0.014, -0.009, 0.005};    // rad/s (~0.8, -0.5, 0.3 deg/s)
static uint8_t pwm[2] = {0, 0}, dirLevel[2] = {HIGH, HIGH};    // [left, right]
static double trackSpeed[2] = {0, 0};  // mm/s
static double pitchRock = 0;           // rad, nose up while accelerating
static double linear[3] = {0, 0, 0};   // the robot's own acceleration, mm/s^2
static double omega[3] = {0, 0, 0};    // body rate, rad/s
static uint32_t rng = 12345;

static double noise(double sigma) {  // roughly normal: sum of 4 uniforms
  double sum = 0;
  for (int i = 0; i < 4; i++) {
    rng = rng * 1664525u + 1013904223u;
    sum += (rng >> 8) / 16777216.0 - 0.5;
  }
  return sum * sigma * 1.732;
}

static void rotate(double *v, const double *w, double dt) {  // v <- rotation by -w dt (body sees the world turn back)
  double rate = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  if (rate * dt < 1e-12) return;
  double k[3] = {w[0] / rate, w[1] / rate, w[2] / rate}, a = -rate * dt;
  double c = cos(a), s = sin(a);
  double kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
  double kxv[3] = {k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]};
  for (int i = 0; i < 3; i++) v[i] = v[i] * c + kxv[i] * s + k[i] * kv * (1 - c);
}

static double target(int i) {  // track speed the PWM settles at, mm/s
  double p = pwm[i] < 40 ? 0 : (pwm[i] - 40) * 2.0;
  return dirLevel[i] == HIGH ? p : -p;
}

static void physics(double dt) {
  double prevV = 0.5 * (trackSpeed[0] + trackSpeed[1]);
  for (int i = 0; i < 2; i++) trackSpeed[i] += (target(i) - trackSpeed[i]) * dt / (0.08 + dt);
  double v = 0.5 * (trackSpeed[0] + trackSpeed[1]);
  double accel = (v - prevV) / dt;
  double yawRate = (trackSpeed[1] - trackSpeed[0]) / 150.0 * 0.8;  // rad/s, 150 mm track width
  double rockTarget = -accel / 1000.0 * (M_PI / 180.0);             // 1 deg per m/s^2, nose up
  double prevRock = pitchRock;
  pitchRock += (rockTarget - pitchRock) * dt / (0.05 + dt);
  omega[0] = 0;
  omega[1] = (pitchRock - prevRock) / dt;
  omega[2] = yawRate;
  rotate(up, omega, dt);
  linear[0] = accel;
  linear[1] = v * yawRate;  // centripetal: zero on a spin in place
  linear[2] = 0;
}

static void advance() {
  const uint64_t step = 1000;  // 1 kHz physics
  while (simUs + step <= nowUs) {
    simUs += step;
    physics(step * 1e-6);
  }
}

static int16_t sample(double v, double lsb) {
  double r = v / lsb;
  if (r > 32767) r = 32767;
  if (r < -32768) r = -32768;
  return (int16_t)lround(r);
}

// ---------------------------------------------------------------- Arduino core
unsigned long micros() { nowUs += 4; deliverDue(); return (unsigned long)(uint32_t)nowUs; }
unsigned long millis() { nowUs += 4; deliverDue(); return (unsigned long)(uint32_t)(nowUs / 1000); }
void delay(unsigned long ms) { nowUs += ms * 1000ULL; }
void delayMicroseconds(unsigned int us) { nowUs += us; }
void pinMode(uint8_t, uint8_t) {}
void digitalWrite(uint8_t pin, uint8_t val) {
  if (pin == 8) dirLevel[0] = val;  // TB6612: BIN1 = left
  if (pin == 7) dirLevel[1] = val;  // AIN1 = right
}
int digitalRead(uint8_t) { return LOW; }
int analogRead(uint8_t) { return 0; }
void analogWrite(uint8_t pin, int val) {
  advance();
  if (pin == 6) pwm[0] = (uint8_t)val;
  if (pin == 5) pwm[1] = (uint8_t)val;
}

void HardwareSerial::begin(unsigned long) {}
int HardwareSerial::available() { return (int)(inboxLen - inboxPos); }
int HardwareSerial::read() { return inboxPos < inboxLen ? inbox[inboxPos++] : -1; }
size_t HardwareSerial::write(const uint8_t *buf, size_t n) { return fwrite(buf, 1, n, stdout); }

// ---------------------------------------------------------------- MPU6050 on I2C
static uint8_t reg = 0;
static uint8_t out[14];
static int outPos = 0, outLen = 0;

void TwoWire::begin() {}
void TwoWire::setClock(uint32_t) {}
void TwoWire::setWireTimeout(uint32_t, bool) {}
void TwoWire::beginTransmission(uint8_t) { reg = 0xFF; }
size_t TwoWire::write(uint8_t value) { if (reg == 0xFF) reg = value; return 1; }
uint8_t TwoWire::endTransmission(bool) { return 0; }
uint8_t TwoWire::requestFrom(uint8_t, uint8_t quantity) {
  nowUs += 300;  // a 14-byte read at 400 kHz
  advance();
  outPos = 0;
  if (reg == 0x75) { out[0] = 0x68; outLen = 1; return 1; }
  if (reg != 0x3B || quantity != 14) { outLen = 0; return 0; }
  bool moving = pwm[0] || pwm[1];
  int16_t words[7];
  for (int i = 0; i < 3; i++) {
    double shake = moving ? noise(600.0) : 0.0;  // track vibration
    words[i] = sample(up[i] + linear[i] + OFFSET[i] + noise(40.0) + shake, 9806.65 / 8192.0);
  }
  words[3] = 0;  // temperature
  for (int i = 0; i < 3; i++)
    words[4 + i] = sample(omega[i] + GYRO_BIAS[i] + noise(0.002), (M_PI / 180.0) / 65.5);
  for (int i = 0; i < 7; i++) { out[2 * i] = (uint8_t)(words[i] >> 8); out[2 * i + 1] = (uint8_t)words[i]; }
  outLen = 14;
  fprintf(stderr, "TRUTH %lu %.0f %.0f %.0f\n", (unsigned long)(nowUs / 1000), linear[0], linear[1], linear[2]);
  return 14;
}
int TwoWire::read() { return outPos < outLen ? out[outPos++] : -1; }

int main(int argc, char **argv) {
  if (argc > 1) {  // "2:w;5:a"
    char *spec = strdup(argv[1]);
    for (char *tok = strtok(spec, ";"); tok && nCommands < 16; tok = strtok(nullptr, ";")) {
      char *colon = strchr(tok, ':');
      if (!colon) continue;
      *colon = 0;
      commands[nCommands].t = atof(tok);
      strncpy(commands[nCommands].text, colon + 1, sizeof(commands[nCommands].text) - 1);
      nCommands++;
    }
  }
  uint64_t endUs = (uint64_t)((argc > 2 ? atof(argv[2]) : 4.0) * 1e6);
  bool level = argc > 3 && strcmp(argv[3], "level") == 0;
  double pitch = level ? 0 : 6.0 * M_PI / 180.0, roll = level ? 0 : 4.0 * M_PI / 180.0;
  up[0] = -G * sin(pitch);  // nose up the slope: "up" leans back
  up[1] = G * sin(roll) * cos(pitch);
  up[2] = G * cos(roll) * cos(pitch);
  setup();
  while (nowUs < endUs) loop();
  return 0;
}
