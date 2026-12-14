// ESP32-WROOM-32: float32 student, Serial 115200. No lamp GPIO is driven.
#include <Arduino.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "student_model.h"

char line[768];
size_t used = 0;
bool discard = false;

void handleLine() {
  char* context = nullptr;
  char* command = strtok_r(line, " \t", &context);
  if (!command) return;
  if (strcmp(command, "PING") == 0) {
    Serial.print("PONG");
    char* tag = strtok_r(nullptr, " \t", &context);
    if (tag) { Serial.print(' '); Serial.print(tag); }
    Serial.println();
  } else if (strcmp(command, "INFO") == 0) {
    Serial.print("INFO student_mlp float32 29 32 16 2 sha256=");
    Serial.println(traffic_student::kCheckpointSha256);
  } else if (strcmp(command, "SELFTEST") == 0) {
    float error;
    const bool passed = traffic_student::selfTest(error);
    Serial.print(passed ? "SELFTEST OK max_abs_error=" : "SELFTEST FAIL max_abs_error=");
    Serial.println(error, 9);
  } else if (strcmp(command, "INFER") == 0) {
    char* token = strtok_r(nullptr, " \t", &context);
    if (!token || token[0] < '0' || token[0] > '9') {
      Serial.println("ERR invalid-request-id"); return;
    }
    char* end = nullptr;
    const unsigned long long parsed_id = strtoull(token, &end, 10);
    if (*end || parsed_id > UINT32_MAX) { Serial.println("ERR invalid-request-id"); return; }
    float input[traffic_student::kInputSize];
    for (size_t i = 0; i < traffic_student::kInputSize; ++i) {
      token = strtok_r(nullptr, " \t", &context);
      if (!token) { Serial.println("ERR expected-29-features"); return; }
      input[i] = strtof(token, &end);
      if (end == token || *end || !std::isfinite(input[i]) || input[i] < 0.0f || input[i] > 1.0f) {
        Serial.println("ERR invalid-feature"); return;
      }
    }
    if (strtok_r(nullptr, " \t", &context)) { Serial.println("ERR extra-features"); return; }
    float output[traffic_student::kOutputSize];
    const uint32_t started = micros();
    if (!traffic_student::forward(input, output)) { Serial.println("ERR non-finite-output"); return; }
    const int selected = traffic_student::action(output);
    const uint32_t elapsed = micros() - started;
    Serial.print("RESULT "); Serial.print(static_cast<uint32_t>(parsed_id));
    Serial.print(' '); Serial.print(selected);
    Serial.print(' '); Serial.print(output[0], 9);
    Serial.print(' '); Serial.print(output[1], 9);
    Serial.print(' '); Serial.println(elapsed);
  } else {
    Serial.println("ERR unknown-command");
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("READY student_inference v1");
}

void loop() {
  while (Serial.available() > 0) {
    const char ch = static_cast<char>(Serial.read());
    if (ch == '\r') continue;
    if (ch == '\n') {
      line[used] = '\0';
      if (discard) Serial.println("ERR line-too-long");
      else handleLine();
      used = 0;
      discard = false;
    } else if (!discard) {
      if (used < sizeof(line) - 1) line[used++] = ch;
      else discard = true;
    }
  }
  delay(1);
}
