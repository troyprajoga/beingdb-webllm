// Decoding grammar (xgrammar EBNF, used by WebLLM's response_format "grammar")
// generated from BeingDB.predicates(). It constrains the model's tokens to the
// DSL's surface shape with real predicate names, arities and literal types.
// It checks nothing semantic: BeingDB still validates and executes every query.

const LITERAL = {
  atom: "atom",
  string: "string",
  year: "year",
  integer: "integer",
  decimal: "decimal",
  boolean: "boolean",
  year_month: "yearmonth",
  date: "date",
  uri: "uri",
};

// Every atom stored in the pack, at any argument position (one query per predicate).
export function packAtoms(db, meta = db.predicates()) {
  const atoms = new Set();
  for (const p of meta.predicates) {
    const vars = p.arguments.map((_, i) => `A${i}`);
    const r = db.query(`find ${vars.join(", ")}\nwhere\n  ${p.name}(${vars.join(", ")})`);
    if (r.status !== "ok") throw new Error(`atom query failed for ${p.name}`);
    for (const row of r.response.results) for (const v of vars) if (row[v]?.type === "atom") atoms.add(row[v].value);
  }
  return [...atoms].sort();
}

// Alternatives as a prefix tree, so the matcher tracks one branch instead of every name.
function prefixTree(words) {
  const node = (ws) => {
    const groups = new Map();
    let end = false;
    for (const w of ws) {
      if (w === "") end = true;
      else groups.set(w[0], [...(groups.get(w[0]) || []), w]);
    }
    const alts = [...groups.values()].map((g) => {
      let n = g[0].length;
      for (const w of g) while (!w.startsWith(g[0].slice(0, n))) n--;
      const rest = g.map((w) => w.slice(n));
      return `"${g[0].slice(0, n)}"${rest.some((r) => r !== "") ? ` ${node(rest)}` : ""}`;
    });
    return `(${[...alts, ...(end ? ['""'] : [])].join(" | ")})`;
  };
  return node(words);
}

// atoms (strict grammar, Experiment 2 step 4): only these names can be written as atoms, and the
// first clause must be a predicate. They are allowed at any atom position, not only where they
// occur, so BeingDB can still prove and repair swapped arguments.
export function buildGrammar(meta, { allowUnsupported = true, atoms = null } = {}) {
  const arg = (types) => `(${["var", '"_"', ...new Set(types.map((t) => LITERAL[t] || "literal"))].join(" | ")})`;
  const patterns = meta.predicates.map(
    (p) => `"${p.name}(" ${p.arguments.map((a) => arg(a.types)).join(' ", " ')} ")"`,
  );
  // Lines are newline-separated (not terminated) so the model can stop right
  // after its last clause. Counts and lengths are bounded because small models
  // otherwise sometimes repeat a clause or grow a name until max_tokens.
  return String.raw`
root ::= ${allowUnsupported ? "query | unsupported" : "query"}
unsupported ::= "UNSUPPORTED: " [^\n]{1,200}
query ::= "find " ("distinct ")? item (", " item){0,5} "\nwhere" ${atoms ? `"\\n  " pattern line{0,7}` : "line{1,8}"} block{0,3} tail
item ::= var | aggregate
line ::= "\n  " clause
inner ::= "\n    " clause
block ::= "\n  not" inner{1,4} | "\n  optional" inner{1,4} | "\n  either" inner{1,4} ("\n  or" inner{1,4}){1,3}
clause ::= pattern | var " " op " " value | var " between " value " and " value | var " contains " string
op ::= "=" | "!=" | "<=" | ">=" | "<" | ">"
value ::= var | year | integer | decimal | atom | string
tail ::= ("\norder by " item dir (", " item dir){0,2})? ("\nlimit " [1-9] [0-9]{0,3})?
aggregate ::= ("count" | "sum" | "avg" | "min" | "max") "(" var ")"
dir ::= " ascending" | " descending"
var ::= [A-Z] [A-Za-z0-9_]{0,23}
atom ::= ${atoms ? prefixTree(atoms) : "[a-z] [a-z0-9_]{0,63}"}
string ::= "\"" [^"\n]{0,100} "\""
year ::= "@" [0-9] [0-9] [0-9] [0-9]
yearmonth ::= year "-" [0-9] [0-9]
date ::= yearmonth "-" [0-9] [0-9]
integer ::= "-"? [0-9]+
decimal ::= "-"? [0-9]+ "." [0-9]+
boolean ::= "true" | "false"
uri ::= "<" [^>\n]+ ">"
literal ::= atom | string | year | integer | decimal
pattern ::= ${patterns.join("\n  | ")}
`.trim();
}
