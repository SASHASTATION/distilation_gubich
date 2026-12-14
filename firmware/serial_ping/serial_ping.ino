// ESP32-WROOM-32: newline-delimited USB/UART check, 115200 baud.
// PING -> PONG; PING 1 -> PONG 1. No GPIO or model inference is used.
#include <Arduino.h>
#include <string.h>

char line[64];
size_t used = 0;
bool discard = false;

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("READY serial_ping v1");
}

void loop() {
  while (Serial.available() > 0) {
    const char ch = static_cast<char>(Serial.read());
    if (ch == '\r') continue;
    if (ch == '\n') {
      if (discard) {
        Serial.println("ERR line-too-long");
      } else {
        line[used] = '\0';
        if (strcmp(line, "PING") == 0) {
          Serial.println("PONG");
        } else if (strncmp(line, "PING ", 5) == 0) {
          Serial.print("PONG ");
          Serial.println(line + 5);
        } else if (used > 0) {
          Serial.println("ERR unknown-command");
        }
      }
      used = 0;
      discard = false;
    } else if (!discard) {
      if (used < sizeof(line) - 1) line[used++] = ch;
      else discard = true;
    }
  }
  delay(1);
}
