// node --test: locally fine-tuned models are the base model's record with other weights.
import { test } from "node:test";
import assert from "node:assert/strict";
import { prebuiltAppConfig } from "@mlc-ai/web-llm";
import { withLocalModels } from "../src/local-models.js";

test("local models reuse the base model's library and settings, with weights from this server", () => {
  const list = withLocalModels(prebuiltAppConfig.model_list, "http://localhost:8010");
  assert.deepEqual(list.slice(0, prebuiltAppConfig.model_list.length), prebuiltAppConfig.model_list);
  const local = list.filter((m) => m.base_model);
  assert.ok(local.length >= 1);
  for (const m of local) {
    const base = list.find((b) => b.model_id === m.base_model);
    assert.equal(m.model_lib, base.model_lib);
    assert.deepEqual(m.overrides, base.overrides);
    assert.equal(m.model, `http://localhost:8010/vendor/models/${m.model_id}/resolve/main/`);
    assert.equal(list.filter((b) => b.model_id === m.model_id).length, 1);
  }
});
