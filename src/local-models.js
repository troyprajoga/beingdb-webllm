// Models fine-tuned on this machine (eval/finetune), served from vendor/models/<id>/resolve/main/
// (git-ignored). Each one reuses its base model's WebLLM record: same shapes, same compiled WebGPU
// library, other weights. The browser caches weights by address, so retrained weights need a new id.
const LOCAL = [
  { id: "Llama-3.2-1B-BeingDB-r1-q4f16_1-MLC", base: "Llama-3.2-1B-Instruct-q4f16_1-MLC" },
  { id: "Llama-3.2-1B-BeingDB-r1-q0f16-MLC", base: "Llama-3.2-1B-Instruct-q0f16-MLC" },
  { id: "Llama-3.2-3B-BeingDB-r1-q4f16_1-MLC", base: "Llama-3.2-3B-Instruct-q4f16_1-MLC" },
];

// prebuilt: WebLLM's model_list. Returns it with the local models added.
export function withLocalModels(prebuilt, origin = globalThis.location?.origin ?? "http://localhost") {
  const local = LOCAL.flatMap(({ id, base }) => {
    const record = prebuilt.find((m) => m.model_id === base);
    return record ? [{ ...record, model_id: id, model: `${origin}/vendor/models/${id}/resolve/main/`, base_model: base }] : [];
  });
  return [...prebuilt, ...local];
}
