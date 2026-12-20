// Schema gaps (Experiment 2, step 3): the words of a question that no BeingDB
// predicate mentions in its name, argument roles or description. "What price
// did Tape Tape sell for?" -> ["price"]: a hint that nothing records the answer.
//
// Built from the live pack, so other data gives other gaps. Names, years, numbers
// and quoted text are masked first. The only word list is closed-class English:
// grammar words, and words for what queries already express (counting, order,
// comparison, time, negation). It names no topic a question could be about.
import { stem, sameFamily } from "./prune.js";
import { maskQuestion } from "./retrieve.js";

const GENERAL = new Set(
  (
    // grammar words
    "a an the and or but nor so if then than as of in on at to for by with from into onto about over under through across along around per via within without " +
    "is are was were be been being am do does did done has have had can could will would shall should may might must " +
    "i me my we us our you your he him his she her hers it its they them their theirs this that these those there here " +
    "what which who whom whose when where why how whether " +
    // instructions and filler
    "show list give tell find name display return get please also just only ever even still yet already now currently " +
    // quantity, comparison and set words
    "all any each every some none no not never nothing both either neither other others another else same different distinct various several " +
    "many much few more most less least fewer enough number count amount total sum average mean maximum minimum pair pairs " +
    "long longer longest short shorter shortest big bigger biggest large larger largest small smaller smallest high higher highest low lower lowest " +
    // order and time words
    "order ordered sort sorted rank ranked ascending descending first last final next previous early earlier earliest late later latest " +
    "new newer newest old older oldest recent recently before after since until during between while again once " +
    "one two three four five six seven eight nine ten eleven twelve dozen hundred thousand"
  ).split(/\s+/),
);

const vocabulary = (meta) => {
  const out = new Set();
  const add = (text) => (text.toLowerCase().match(/[a-z]+/g) || []).forEach((w) => out.add(stem(w)));
  for (const p of meta.predicates) {
    add(p.name.replace(/_/g, " "));
    for (const a of p.arguments) if (a.role) add(a.role.replace(/([a-z])([A-Z])/g, "$1 $2"));
    add(p.description || "");
  }
  return [...out];
};

// meta: db.predicates(). Returns gaps(question) -> words as written, in order.
export function buildGapFinder(meta) {
  const vocab = vocabulary(meta);
  return (question) => {
    const words = maskQuestion(question).toLowerCase().match(/[a-z]+(?:'s)?/g) || [];
    const found = words.filter((w) => {
      if (/^q(text|name|year|num)$/.test(w) || GENERAL.has(w)) return false;
      const s = stem(w);
      return s.length > 2 && !vocab.some((v) => sameFamily(s, v));
    });
    return [...new Set(found)];
  };
}

export const gapNote = (gaps) => (gaps.length ? `\n(No predicate mentions: ${gaps.join(", ")}.)` : "");
