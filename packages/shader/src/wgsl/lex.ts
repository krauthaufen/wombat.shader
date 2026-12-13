// WGSL lexer for the front end (parse.ts).
//
// `>` is never glued to what follows it: `array<vec2<u32>>` closes two
// template lists, and the parser cannot know that here. The expression
// parser puts `>>`, `>=` and `>>=` together again from adjacent tokens.

export type TokenKind = "ident" | "number" | "punct" | "eof";

export interface Token {
  readonly kind: TokenKind;
  readonly text: string;
  /** Offset of the first character in the source. */
  readonly pos: number;
  /** Offset one past the last character. */
  readonly end: number;
}

export class WgslSyntaxError extends Error {
  constructor(message: string, readonly source: string, readonly pos: number, label?: string) {
    const before = source.slice(0, pos);
    const line = before.split("\n").length;
    const col = pos - (before.lastIndexOf("\n") + 1) + 1;
    const text = source.split("\n")[line - 1] ?? "";
    super(`${label ?? "wgsl"}:${line}:${col}: ${message}\n  ${text.trim()}`);
    this.name = "WgslSyntaxError";
  }
}

// Longest first.
const PUNCT = [
  "<<=", "&&", "||", "->", "==", "!=", "<=", "<<", "++", "--",
  "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
  "(", ")", "[", "]", "{", "}", "<", ">", ",", ";", ":", ".", "@", "=",
  "+", "-", "*", "/", "%", "&", "|", "^", "!", "~", "_",
];

const NUMBER = new RegExp(
  "^(?:" +
    "0[xX][0-9a-fA-F]*\\.?[0-9a-fA-F]*[pP][+-]?[0-9]+[fh]?" + // hex float with exponent
    "|0[xX][0-9a-fA-F]+[iu]?" +                               // hex int
    "|[0-9]*\\.[0-9]+(?:[eE][+-]?[0-9]+)?[fh]?" +             // .5  1.5  1.5e3
    "|[0-9]+\\.(?:[eE][+-]?[0-9]+)?[fh]?" +                   // 1.  1.e3
    "|[0-9]+[eE][+-]?[0-9]+[fh]?" +                           // 1e3
    "|[0-9]+[iufh]?" +                                        // 1  1u  1f
  ")",
);
const IDENT = /^(?:[_\p{XID_Start}][\p{XID_Continue}]+|[\p{XID_Start}])/u;

export function lex(source: string, label?: string): Token[] {
  const out: Token[] = [];
  let i = 0;
  const n = source.length;
  while (i < n) {
    const c = source[i]!;
    if (c === " " || c === "\t" || c === "\n" || c === "\r") { i++; continue; }
    if (c === "/" && source[i + 1] === "/") {
      while (i < n && source[i] !== "\n") i++;
      continue;
    }
    if (c === "/" && source[i + 1] === "*") {
      // block comments nest
      let depth = 1;
      const start = i;
      i += 2;
      while (i < n && depth > 0) {
        if (source[i] === "/" && source[i + 1] === "*") { depth++; i += 2; }
        else if (source[i] === "*" && source[i + 1] === "/") { depth--; i += 2; }
        else i++;
      }
      if (depth > 0) throw new WgslSyntaxError("unterminated block comment", source, start, label);
      continue;
    }
    const rest = source.slice(i, i + 96);
    if ((c >= "0" && c <= "9") || (c === "." && /[0-9]/.test(source[i + 1] ?? ""))) {
      const m = NUMBER.exec(rest);
      if (m) {
        out.push({ kind: "number", text: m[0], pos: i, end: i + m[0].length });
        i += m[0].length;
        continue;
      }
    }
    const id = IDENT.exec(rest);
    if (id) {
      out.push({ kind: "ident", text: id[0], pos: i, end: i + id[0].length });
      i += id[0].length;
      continue;
    }
    const p = PUNCT.find((x) => source.startsWith(x, i));
    if (p === undefined) throw new WgslSyntaxError(`unexpected character '${c}'`, source, i, label);
    out.push({ kind: "punct", text: p, pos: i, end: i + p.length });
    i += p.length;
  }
  out.push({ kind: "eof", text: "", pos: n, end: n });
  return out;
}
