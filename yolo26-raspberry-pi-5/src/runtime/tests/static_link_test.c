#include <stdio.h>
#include <stdlib.h>

#include "arm_yolo26n.h"

const arm_runtime_api* arm_identity_get_api(void);

int main(void) {
  const arm_runtime_api* yolo = arm_yolo26n_get_api();
  const arm_runtime_api* identity = arm_identity_get_api();
  const char model[] = "identity";
  arm_runtime* runtime = NULL;
  if (yolo->create(model, sizeof(model) - 1, &runtime) != ARM_RUNTIME_INVALID_MODEL ||
      runtime != NULL) {
    fputs("YOLO26n should reject an identity model\n", stderr);
    return EXIT_FAILURE;
  }
  if (identity->create(model, sizeof(model) - 1, &runtime) != ARM_RUNTIME_OK) {
    fputs("identity runtime should accept its model\n", stderr);
    return EXIT_FAILURE;
  }
  const float input = 42.0f;
  float output = 0.0f;
  const arm_runtime_status status =
      identity->execute(runtime, &input, sizeof(input), &output, sizeof(output));
  identity->destroy(runtime);
  if (status != ARM_RUNTIME_OK || output != input) {
    fprintf(stderr, "identity inference failed (%s)\n", identity->status_message(status));
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
