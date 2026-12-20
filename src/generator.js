// The only model-specific module: a WebLLM chat model that turns the prompt
// messages into a grammar-constrained reply. Weights are fetched once (Hugging
// Face, via WebLLM's prebuilt config), cached by the browser and run locally on WebGPU.
import * as webllm from "../vendor/web-llm/index.js";
import { isGpuLost } from "./errors.js";
import { withLocalModels } from "./local-models.js";

export const DEFAULT_MODEL = "Llama-3.2-3B-Instruct-q4f16_1-MLC";

// topP undefined = the model's own mlc-chat-config default (irrelevant at temperature 0).
// contextWindow undefined = the model's WebLLM default (4096 for the small models).
export const DEFAULT_GENERATION = { seed: 1, maxTokens: 200, repetitionPenalty: 1.0, topP: undefined, contextWindow: undefined };

export const prebuiltModels = () => withLocalModels(webllm.prebuiltAppConfig.model_list);
const appConfig = () => ({ ...webllm.prebuiltAppConfig, model_list: prebuiltModels() });

// Request fields added for particular model families; reported in benchmark configs.
export function modelSpecificRequest(modelId) {
  // Qwen3-family models think by default; the task wants the query only.
  return modelId.startsWith("Qwen3") ? { extra_body: { enable_thinking: false } } : {};
}

// min/mean log probability of the reply's tokens, among the tokens the grammar allowed.
export function summariseLogprobs(content) {
  const l = (content ?? []).map((t) => t.logprob).filter(Number.isFinite);
  if (!l.length) return null;
  return { min: Math.min(...l), mean: l.reduce((a, b) => a + b, 0) / l.length, tokens: l.length };
}

export class WebLLMGenerator {
  constructor(modelId = DEFAULT_MODEL, options = {}) {
    this.modelId = modelId;
    this.options = { ...DEFAULT_GENERATION, ...options };
    this.record = prebuiltModels().find((m) => m.model_id === modelId);
    if (!this.record) throw new Error(`${modelId} is not in WebLLM's prebuilt model list`);
  }

  isCached() {
    return webllm.hasModelInCache(this.modelId, appConfig());
  }

  deleteFromCache() {
    return webllm.deleteModelAllInfoInCache(this.modelId, appConfig());
  }

  // The resolved mlc-chat-config (model defaults + WebLLM overrides) once loaded.
  chatConfig() {
    return this.engine?.loadedModelIdToChatConfig?.get(this.modelId);
  }

  async load(onProgress) {
    const t = performance.now();
    this.onProgress = onProgress;
    this.mark = this.popn = null; // they belong to one engine
    // A larger KV cache (context window) changes memory use, not the model or its decoding.
    const chatOpts = this.options.contextWindow ? { context_window_size: this.options.contextWindow } : undefined;
    this.engine = await webllm.CreateMLCEngine(this.modelId, { initProgressCallback: onProgress, appConfig: appConfig() }, chatOpts);
    this.loadMs = performance.now() - t;
    return this.loadMs;
  }

  // After the GPU device is lost WebLLM disposes the engine; build a new one (weights come from the cache).
  async restart() {
    await this.engine?.unload().catch(() => {});
    return this.load(this.onProgress);
  }

  // format: a WebLLM response_format (here an xgrammar EBNF grammar), or undefined for free text.
  async complete(messages, format, { temperature = 0, maxTokens: maxTokensOverride, seed: seedOverride, rewind = false } = {}) {
    const { repetitionPenalty, topP } = this.options;
    const seed = seedOverride ?? this.options.seed;
    const maxTokens = maxTokensOverride ?? this.options.maxTokens;
    const request = {
      temperature,
      seed,
      // Queries must repeat variable names; the model default (1.05-1.1) penalises that.
      repetition_penalty: repetitionPenalty,
      max_tokens: maxTokens,
      ...(topP !== undefined ? { top_p: topP } : {}),
      ...modelSpecificRequest(this.modelId),
      // Token confidence. WebLLM divides by the temperature before it reports
      // probabilities, so at temperature 0 they are all 1: take the top token at
      // temperature 1 instead (same greedy reply, real probabilities).
      ...(this.options.confidence ? { logprobs: true, ...(temperature === 0 ? { temperature: 1, top_p: 1e-6 } : {}) } : {}),
    };
    const t = performance.now();
    if (!rewind) this.mark = null; // this request may replace what is in the cache
    const rewound = rewind && this.rewindTo(messages);
    const create = () => this.engine.chat.completions.create({ messages, ...(format ? { response_format: format } : {}), ...request });
    let r;
    try {
      r = await create();
    } catch (e) {
      const msg = String(e?.message ?? e);
      const lostGpu = isGpuLost(e);
      // WebLLM (seen in 0.2.85) can keep a reference to a grammar matcher whose native object is already deleted.
      const staleMatcher = !lostGpu && /deleted|grammar ?matcher/i.test(msg);
      if (!this.options.recoverErrors || !(lostGpu || staleMatcher)) throw e;
      this.options.onRecover?.(e, lostGpu ? "gpu" : "grammar");
      if (lostGpu) await this.restart();
      // Drop the stale matcher without disposing it again, so WebLLM builds a fresh one; reload only as a fallback.
      else if (!this.dropGrammarMatcher()) await this.engine.reload(this.modelId);
      r = await create();
    }
    if (rewind && !rewound) this.markPrompt(messages, r.usage);
    const confidence = this.options.confidence ? summariseLogprobs(r.choices[0].logprobs?.content) : undefined;
    return { confidence, rewound, text: r.choices[0].message.content, finish: r.choices[0].finish_reason, ms: performance.now() - t, usage: r.usage, request };
  }

  // ---- Asking the same prompt again without reading it again (voting) ----
  // WebLLM only reuses its KV cache when a request continues the conversation, so
  // a second sample of one prompt would read all of it again (~5 s here). These two
  // cut the cache back to just before the question instead; the request then
  // continues from there. Private WebLLM state: any surprise means a normal full read.

  pipeline() {
    return this.engine?.loadedModelIdToPipeline?.get(this.modelId);
  }

  // After a full read of `messages`, remember how many tokens come before the last message.
  markPrompt(messages, usage) {
    // A repair continues the marked prompt, so the cache still starts with it.
    if (this.mark && JSON.stringify(messages.slice(0, this.mark.size)) === this.mark.key) return;
    this.mark = null;
    if (this.rewindDisabled || messages.length < 3) return;
    try {
      const p = this.pipeline();
      const conv = p.conversation;
      const reply = conv.messages.at(-1);
      const text = reply[2];
      reply[2] = undefined; // as it was when the prompt was read: an empty reply header
      let tail;
      try {
        tail = conv.getPromptArrayLastRound(p.config).reduce((n, s) => n + p.tokenizer.encode(s).length, 0);
      } finally {
        reply[2] = text;
      }
      const history = usage.prompt_tokens - tail;
      if (history > 0 && p.filledKVCacheLength >= usage.prompt_tokens)
        this.mark = { key: JSON.stringify(messages), size: messages.length, history, turns: conv.messages.length - 2 };
    } catch (e) {
      this.disableRewind(e);
    }
  }

  rewindTo(messages) {
    if (this.rewindDisabled || !this.mark || this.mark.key !== JSON.stringify(messages)) return false;
    const p = this.pipeline();
    try {
      this.popn ??= this.cachePop(p);
      this.popn(p.filledKVCacheLength - this.mark.history);
      p.filledKVCacheLength = this.mark.history;
      p.conversation.messages.length = this.mark.turns;
      p.finishReason = "stop";
      return true;
    } catch (e) {
      this.disableRewind(e);
      p?.resetChat?.();
      return false;
    }
  }

  disableRewind(e) {
    this.rewindDisabled = String(e?.message ?? e);
    this.mark = null;
    console.warn(`prompt reuse disabled: ${this.rewindDisabled}`);
  }

  // TVM's kv_state_popn, with the runtime's own integer type: that class is not
  // exported, so take it from the arguments WebLLM passes when it resets the cache.
  cachePop(p) {
    p.tvm.beginScope();
    let f;
    try {
      f = p.tvm.detachFromCurrentScope(p.tvm.getGlobalFunc("vm.builtin.kv_state_popn"));
    } finally {
      p.tvm.endScope();
    }
    const { fclearKVCaches, fKVCacheAddSequence } = p;
    let Scalar;
    try {
      p.fclearKVCaches = () => {};
      p.fKVCacheAddSequence = (_, id) => (Scalar = id.constructor);
      p.resetKVCache();
    } finally {
      Object.assign(p, { fclearKVCaches, fKVCacheAddSequence });
    }
    return (n) => {
      p.tvm.beginScope();
      try {
        f(p.kvCache, new Scalar(0, "int64"), new Scalar(n, "int32"));
      } finally {
        p.tvm.endScope();
      }
    };
  }

  // Does a rewound prompt give the same greedy reply as a full read? If not, stop rewinding.
  async checkRewind(messages, format) {
    const full = await this.complete(messages, format, { rewind: true });
    const again = await this.complete(messages, format, { rewind: true });
    const same = again.text === full.text;
    if (again.rewound && !same) this.disableRewind("a rewound prompt gave a different greedy reply");
    return { rewound: again.rewound, same, fullMs: full.ms, rewoundMs: again.ms, disabled: this.rewindDisabled ?? null };
  }

  dropGrammarMatcher() {
    const pipeline = this.engine?.loadedModelIdToPipeline?.get(this.modelId);
    if (!pipeline || !("grammarMatcher" in pipeline)) return false;
    pipeline.grammarMatcher = undefined;
    pipeline.responseFormatCacheKey = undefined;
    return true;
  }
}

export function webgpuInfo() {
  return navigator.gpu
    ? navigator.gpu.requestAdapter().then((a) => (a ? { ok: true, f16: a.features.has("shader-f16") } : { ok: false }))
    : Promise.resolve({ ok: false });
}
