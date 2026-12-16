
#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>

#include "person_detect_model_data.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#ifndef RGB_BUILTIN
#define RGB_BUILTIN 48
#endif

constexpr int IMAGE_SIZE = 96 * 96;
constexpr int ARENA_SIZE = 150 * 1024;
constexpr int BAUD_RATE = 921600;
constexpr float THRESHOLD = 0.5f;

alignas(16) static uint8_t tensor_arena[ARENA_SIZE];
static uint8_t image_buffer[IMAGE_SIZE];

tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

bool ready = false;

void setColor(int r, int g, int b) {
    neopixelWrite(RGB_BUILTIN, r, g, b);
}

void setup() {
    Serial.begin(BAUD_RATE);
    Serial.setRxBufferSize(16384);
    Serial.setTimeout(3000);

    setColor(0, 0, 40);
    delay(2000);

    Serial.println("Initializing model...");

    static tflite::MicroErrorReporter reporter;

    const tflite::Model* model =
        tflite::GetModel(g_person_detect_model_data);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERROR: Model schema mismatch");
        return;
    }

    static tflite::MicroMutableOpResolver<5> resolver;

    resolver.AddAveragePool2D();
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddReshape();
    resolver.AddSoftmax();

    static tflite::MicroInterpreter instance(
        model,
        resolver,
        tensor_arena,
        ARENA_SIZE,
        &reporter
    );

    interpreter = &instance;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERROR: Tensor allocation failed");
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    if (input->type != kTfLiteInt8 ||
        input->bytes != IMAGE_SIZE ||
        output->type != kTfLiteInt8 ||
        output->bytes != 2) {

        Serial.println("ERROR: Unexpected tensor format");
        return;
    }

    Serial.println("MODEL LOADED SUCCESSFULLY");

    Serial.printf(
        "Model size: %u bytes\n",
        (unsigned int)g_person_detect_model_data_len
    );

    Serial.printf(
        "Arena allocated: %u bytes\n",
        ARENA_SIZE
    );

    Serial.printf(
        "Arena used: %u bytes\n",
        (unsigned int)interpreter->arena_used_bytes()
    );

    Serial.printf(
        "Free heap: %u bytes\n",
        ESP.getFreeHeap()
    );

    ready = true;

    setColor(0, 0, 0);

    Serial.println("READY");
}

void loop() {

    if (!ready) {
        delay(1000);
        return;
    }

    static int matched = 0;
    const char header[] = "IMG!";

    while (Serial.available()) {

        char c = Serial.read();

        // Allow laptop to check board readiness
        if (matched == 0 && c == '?') {
            Serial.println("READY");
            continue;
        }

        if (c == header[matched]) {
            matched++;
        } else {
            matched = (c == 'I') ? 1 : 0;
        }

        if (matched != 4) {
            continue;
        }

        matched = 0;

        size_t received = Serial.readBytes(
            image_buffer,
            IMAGE_SIZE
        );

        if (received != IMAGE_SIZE) {
            setColor(0, 0, 0);
            Serial.println("ERROR: Incomplete image");
            return;
        }

        // Convert grayscale uint8 to signed int8
        for (int i = 0; i < IMAGE_SIZE; i++) {
            input->data.int8[i] =
                (int)image_buffer[i] - 128;
        }

        unsigned long start = micros();

        TfLiteStatus status = interpreter->Invoke();

        float inference_ms =
            (micros() - start) / 1000.0f;

        if (status != kTfLiteOk) {
            setColor(0, 0, 0);
            Serial.println("ERROR: Inference failed");
            return;
        }

        float person_score =
            (output->data.int8[1] -
             output->params.zero_point)
            * output->params.scale;

        bool detected = person_score >= THRESHOLD;

        if (detected) {
            setColor(0, 40, 0);
        } else {
            setColor(40, 0, 0);
        }

        Serial.printf(
            "RESULT,%.4f,%d,%.2f\n",
            person_score,
            detected ? 1 : 0,
            inference_ms
        );

        delay(1);
        return;
    }

    delay(1);
}
