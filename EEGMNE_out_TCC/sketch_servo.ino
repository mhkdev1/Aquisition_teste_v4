#include <ESP32Servo.h>

Servo servo;

const int SERVO_PIN = 18;   // pino do sinal do servo
int angle = 90;             // posição inicial (graus)
int stepDeg = 3;            // incremento por “passo”
const int MIN_ANG = -30;
const int MAX_ANG = 180;

void setup() {
  Serial.begin(115200);
  delay(200);

  // S3003 trabalha a ~50 Hz; limites de pulso típicos 500–2500 µs
  servo.setPeriodHertz(50);
  servo.attach(SERVO_PIN, 500, 2500);
  servo.write(angle);

  Serial.println("Pronto. Comandos: L=esq, R=dir, C=centro, [0-9] muda passo.");
  Serial.print("Angulo: "); Serial.println(angle);
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();

    if (c == 'L') {                      // seta ESQUERDA
      angle = max(MIN_ANG, angle - stepDeg);
      servo.write(angle);
    } else if (c == 'R') {               // seta DIREITA
      angle = min(MAX_ANG, angle + stepDeg);
      servo.write(angle);
    } else if (c == 'C') {               // seta CIMA (centraliza)
      angle = 90;
      servo.write(angle);
    } else if (c >= '0' && c <= '9') {   // ajustar passo (0=1°, 9=10°)
      stepDeg = (c - '0');
      if (stepDeg == 0) stepDeg = 1;
      if (stepDeg > 10) stepDeg = 10;
      Serial.print("Novo passo: "); Serial.println(stepDeg);
    }

    // feedback no serial
    Serial.print("angle="); Serial.println(angle);
  }
}
