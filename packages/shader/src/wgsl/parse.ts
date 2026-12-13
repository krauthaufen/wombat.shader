// WGSL parser: source text → syntax tree. No types yet; lower.ts gives
// every expression its type and builds the IR.
//
// Template lists (`vec2<f32>`, `array<T, N>`) are told from `<` the
// comparison by the name in front: only type names and `bitcast` take one.

import { lex, WgslSyntaxError, type Token } from "./lex.js";

export interface Attr { readonly name: string; readonly args: readonly ExprAst[]; readonly pos: number }

/** A type, or a name with template arguments (which are types or expressions). */
export interface TypeAst { readonly name: string; readonly args: readonly (TypeAst | ExprAst)[]; readonly pos: number }

export type ExprAst = { readonly pos: number } & (
  | { readonly kind: "Num"; readonly text: string }
  | { readonly kind: "Bool"; readonly value: boolean }
  | { readonly kind: "Ident"; readonly name: string }
  | { readonly kind: "Unary"; readonly op: "-" | "!" | "~" | "&" | "*"; readonly value: ExprAst }
  | { readonly kind: "Binary"; readonly op: string; readonly lhs: ExprAst; readonly rhs: ExprAst }
  | { readonly kind: "Call"; readonly callee: TypeAst; readonly args: readonly ExprAst[] }
  | { readonly kind: "Index"; readonly value: ExprAst; readonly index: ExprAst }
  | { readonly kind: "Member"; readonly value: ExprAst; readonly name: string }
);

export interface SwitchClause { readonly selectors: readonly (ExprAst | "default")[]; readonly body: readonly StmtAst[] }

export type StmtAst = { readonly pos: number } & (
  | { readonly kind: "Var"; readonly decl: "var" | "let" | "const"; readonly name: string; readonly type?: TypeAst; readonly init?: ExprAst }
  | { readonly kind: "Assign"; readonly op: string; readonly lhs: ExprAst | "_"; readonly rhs: ExprAst }
  | { readonly kind: "IncDec"; readonly op: "++" | "--"; readonly lhs: ExprAst }
  | { readonly kind: "If"; readonly cond: ExprAst; readonly then: readonly StmtAst[]; readonly else?: readonly StmtAst[] }
  | { readonly kind: "For"; readonly init?: StmtAst; readonly cond?: ExprAst; readonly step?: StmtAst; readonly body: readonly StmtAst[] }
  | { readonly kind: "While"; readonly cond: ExprAst; readonly body: readonly StmtAst[] }
  | { readonly kind: "Loop"; readonly body: readonly StmtAst[]; readonly continuing?: readonly StmtAst[]; readonly breakIf?: ExprAst }
  | { readonly kind: "Switch"; readonly value: ExprAst; readonly clauses: readonly SwitchClause[] }
  | { readonly kind: "Return"; readonly value?: ExprAst }
  | { readonly kind: "Break" }
  | { readonly kind: "Continue" }
  | { readonly kind: "Discard" }
  | { readonly kind: "Block"; readonly body: readonly StmtAst[] }
  | { readonly kind: "Call"; readonly call: ExprAst & { kind: "Call" } }
);

export interface StructMemberAst { readonly name: string; readonly type: TypeAst; readonly attrs: readonly Attr[]; readonly pos: number }
export interface ParamAst { readonly name: string; readonly type: TypeAst; readonly attrs: readonly Attr[]; readonly pos: number }

export type DeclAst = { readonly pos: number; readonly attrs: readonly Attr[] } & (
  | { readonly kind: "Struct"; readonly name: string; readonly members: readonly StructMemberAst[] }
  | { readonly kind: "Alias"; readonly name: string; readonly type: TypeAst }
  | { readonly kind: "Const"; readonly name: string; readonly type?: TypeAst; readonly init: ExprAst }
  | { readonly kind: "Override"; readonly name: string; readonly type?: TypeAst; readonly init?: ExprAst }
  /** `template`: what stands in `var<…>` (address space, access mode). */
  | { readonly kind: "Var"; readonly name: string; readonly template: readonly string[]; readonly type?: TypeAst; readonly init?: ExprAst }
  | {
      readonly kind: "Fn"; readonly name: string; readonly params: readonly ParamAst[];
      readonly returnType?: TypeAst; readonly returnAttrs: readonly Attr[]; readonly body: readonly StmtAst[];
    }
);

/** Names that are followed by a template list when `<` comes next. */
const TEMPLATED = /^(?:vec[234]|mat[234]x[234]|array|atomic|ptr|bitcast|texture_\w+|binding_array)$/;

const BINARY_PRECEDENCE: Record<string, number> = {
  "||": 1, "&&": 2, "|": 3, "^": 4, "&": 5,
  "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7,
  "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10,
};
/** Lowest precedence allowed inside a template list: no comparisons and no shifts, so `>` and `>>` close lists. */
const TEMPLATE_ARG_PRECEDENCE = 9;

export function parseWgslSource(source: string, label?: string): DeclAst[] {
  return new Parser(source, label).module();
}

class Parser {
  private readonly toks: Token[];
  private i = 0;

  constructor(private readonly source: string, private readonly label: string | undefined) {
    this.toks = lex(source, label);
  }

  // ── token helpers ──────────────────────────────────────────────────

  private get tok(): Token { return this.toks[this.i]!; }
  private peek(n = 1): Token { return this.toks[Math.min(this.i + n, this.toks.length - 1)]!; }
  private fail(message: string, pos = this.tok.pos): never { throw new WgslSyntaxError(message, this.source, pos, this.label); }
  private is(text: string): boolean { return this.tok.kind !== "number" && this.tok.text === text; }
  private accept(text: string): boolean {
    if (!this.is(text)) return false;
    this.i++;
    return true;
  }
  private expect(text: string): Token {
    if (!this.is(text)) this.fail(`expected '${text}', found '${this.tok.text || "end of input"}'`);
    return this.toks[this.i++]!;
  }
  private ident(): Token {
    if (this.tok.kind !== "ident") this.fail(`expected a name, found '${this.tok.text || "end of input"}'`);
    return this.toks[this.i++]!;
  }

  // ── module ─────────────────────────────────────────────────────────

  module(): DeclAst[] {
    const out: DeclAst[] = [];
    while (this.tok.kind !== "eof") {
      if (this.accept(";")) continue;
      // directives say nothing the IR keeps
      if (this.is("enable") || this.is("requires") || this.is("diagnostic")) {
        while (!this.is(";") && this.peek(0).kind !== "eof") this.i++;
        this.expect(";");
        continue;
      }
      const d = this.decl();
      if (d !== undefined) out.push(d);
    }
    return out;
  }

  private attrs(): Attr[] {
    const out: Attr[] = [];
    while (this.is("@")) {
      const pos = this.tok.pos;
      this.i++;
      const name = this.ident().text;
      const args: ExprAst[] = [];
      if (this.accept("(")) {
        while (!this.is(")")) {
          args.push(this.expr());
          if (!this.accept(",")) break;
        }
        this.expect(")");
      }
      out.push({ name, args, pos });
    }
    return out;
  }

  private decl(): DeclAst | undefined {
    const attrs = this.attrs();
    const pos = this.tok.pos;
    if (this.accept("struct")) {
      const name = this.ident().text;
      this.expect("{");
      const members: StructMemberAst[] = [];
      while (!this.is("}")) {
        const mattrs = this.attrs();
        const m = this.ident();
        this.expect(":");
        members.push({ name: m.text, type: this.type(), attrs: mattrs, pos: m.pos });
        if (!this.accept(",")) break;
      }
      this.expect("}");
      this.accept(";");
      return { kind: "Struct", name, members, attrs, pos };
    }
    if (this.accept("alias")) {
      const name = this.ident().text;
      this.expect("=");
      const type = this.type();
      this.expect(";");
      return { kind: "Alias", name, type, attrs, pos };
    }
    if (this.accept("const_assert")) {
      this.expr();
      this.expect(";");
      return undefined;
    }
    if (this.accept("const")) {
      const name = this.ident().text;
      const type = this.accept(":") ? this.type() : undefined;
      this.expect("=");
      const init = this.expr();
      this.expect(";");
      return { kind: "Const", name, init, attrs, pos, ...(type ? { type } : {}) };
    }
    if (this.accept("override")) {
      const name = this.ident().text;
      const type = this.accept(":") ? this.type() : undefined;
      const init = this.accept("=") ? this.expr() : undefined;
      this.expect(";");
      return { kind: "Override", name, attrs, pos, ...(type ? { type } : {}), ...(init ? { init } : {}) };
    }
    if (this.accept("var")) {
      const template: string[] = [];
      if (this.accept("<")) {
        while (!this.is(">")) {
          template.push(this.ident().text);
          if (!this.accept(",")) break;
        }
        this.expect(">");
      }
      const name = this.ident().text;
      const type = this.accept(":") ? this.type() : undefined;
      const init = this.accept("=") ? this.expr() : undefined;
      this.expect(";");
      return { kind: "Var", name, template, attrs, pos, ...(type ? { type } : {}), ...(init ? { init } : {}) };
    }
    if (this.accept("fn")) {
      const name = this.ident().text;
      this.expect("(");
      const params: ParamAst[] = [];
      while (!this.is(")")) {
        const pattrs = this.attrs();
        const p = this.ident();
        this.expect(":");
        params.push({ name: p.text, type: this.type(), attrs: pattrs, pos: p.pos });
        if (!this.accept(",")) break;
      }
      this.expect(")");
      let returnType: TypeAst | undefined;
      let returnAttrs: Attr[] = [];
      if (this.accept("->")) {
        returnAttrs = this.attrs();
        returnType = this.type();
      }
      const body = this.block();
      return { kind: "Fn", name, params, returnAttrs, body, attrs, pos, ...(returnType ? { returnType } : {}) };
    }
    return this.fail(`expected a declaration, found '${this.tok.text}'`);
  }

  // ── types ──────────────────────────────────────────────────────────

  private type(): TypeAst {
    const name = this.ident();
    return { name: name.text, args: this.is("<") ? this.templateArgs() : [], pos: name.pos };
  }

  private templateArgs(): (TypeAst | ExprAst)[] {
    this.expect("<");
    const args: (TypeAst | ExprAst)[] = [];
    while (!this.is(">")) {
      // a name with its own template list is a type; anything else an expression
      // (a bare name is read by whoever knows what the list means)
      if (this.tok.kind === "ident" && this.peek().text === "<" && TEMPLATED.test(this.tok.text)) args.push(this.type());
      else args.push(this.expr(TEMPLATE_ARG_PRECEDENCE));
      if (!this.accept(",")) break;
    }
    this.expect(">");
    return args;
  }

  // ── statements ─────────────────────────────────────────────────────

  private block(): StmtAst[] {
    this.expect("{");
    const out: StmtAst[] = [];
    while (!this.is("}")) {
      if (this.tok.kind === "eof") this.fail("unterminated block");
      const s = this.stmt();
      if (s !== undefined) out.push(s);
    }
    this.expect("}");
    return out;
  }

  private stmt(): StmtAst | undefined {
    const pos = this.tok.pos;
    // attributes on statements (`@diagnostic(...)`) carry nothing we keep
    this.attrs();
    if (this.accept(";")) return undefined;
    if (this.is("{")) return { kind: "Block", body: this.block(), pos };
    if (this.accept("return")) {
      if (this.accept(";")) return { kind: "Return", pos };
      const value = this.expr();
      this.expect(";");
      return { kind: "Return", value, pos };
    }
    if (this.accept("if")) return this.ifRest(pos);
    if (this.accept("for")) {
      this.expect("(");
      const init = this.is(";") ? undefined : this.simple();
      this.expect(";");
      const cond = this.is(";") ? undefined : this.expr();
      this.expect(";");
      const step = this.is(")") ? undefined : this.simple();
      this.expect(")");
      const body = this.block();
      return { kind: "For", body, pos, ...(init ? { init } : {}), ...(cond ? { cond } : {}), ...(step ? { step } : {}) };
    }
    if (this.accept("while")) {
      const cond = this.expr();
      return { kind: "While", cond, body: this.block(), pos };
    }
    if (this.accept("loop")) {
      this.attrs();
      this.expect("{");
      const body: StmtAst[] = [];
      let continuing: StmtAst[] | undefined;
      let breakIf: ExprAst | undefined;
      while (!this.is("}")) {
        if (this.accept("continuing")) {
          this.expect("{");
          continuing = [];
          while (!this.is("}")) {
            if (this.is("break") && this.peek().text === "if") {
              this.i += 2;
              breakIf = this.expr();
              this.expect(";");
              continue;
            }
            const s = this.stmt();
            if (s !== undefined) continuing.push(s);
          }
          this.expect("}");
          continue;
        }
        const s = this.stmt();
        if (s !== undefined) body.push(s);
      }
      this.expect("}");
      return { kind: "Loop", body, pos, ...(continuing ? { continuing } : {}), ...(breakIf ? { breakIf } : {}) };
    }
    if (this.accept("switch")) {
      const value = this.expr();
      this.attrs();
      this.expect("{");
      const clauses: SwitchClause[] = [];
      while (!this.is("}")) {
        const selectors: (ExprAst | "default")[] = [];
        if (this.accept("default")) selectors.push("default");
        else {
          this.expect("case");
          for (;;) {
            if (this.accept("default")) selectors.push("default");
            else selectors.push(this.expr());
            if (!this.accept(",")) break;
            if (this.is(":") || this.is("{")) break;
          }
        }
        this.accept(":");
        clauses.push({ selectors, body: this.block() });
      }
      this.expect("}");
      return { kind: "Switch", value, clauses, pos };
    }
    if (this.accept("break")) { this.expect(";"); return { kind: "Break", pos }; }
    if (this.accept("continue")) { this.expect(";"); return { kind: "Continue", pos }; }
    if (this.accept("discard")) { this.expect(";"); return { kind: "Discard", pos }; }
    if (this.accept("const_assert")) { this.expr(); this.expect(";"); return undefined; }
    const s = this.simple();
    this.expect(";");
    return s;
  }

  private ifRest(pos: number): StmtAst {
    const cond = this.expr();
    const then = this.block();
    if (!this.accept("else")) return { kind: "If", cond, then, pos };
    if (this.is("if")) {
      const p = this.tok.pos;
      this.i++;
      return { kind: "If", cond, then, else: [this.ifRest(p)], pos };
    }
    return { kind: "If", cond, then, else: this.block(), pos };
  }

  /** Declaration, assignment, increment or call: what may also stand in a `for` header. */
  private simple(): StmtAst {
    const pos = this.tok.pos;
    if (this.is("var") || this.is("let") || this.is("const")) {
      const decl = this.toks[this.i++]!.text as "var" | "let" | "const";
      if (decl === "var" && this.accept("<")) {
        // `var<function>`: the only address space a local has
        while (!this.is(">")) this.i++;
        this.expect(">");
      }
      const name = this.ident().text;
      const type = this.accept(":") ? this.type() : undefined;
      const init = this.accept("=") ? this.expr() : undefined;
      return { kind: "Var", decl, name, pos, ...(type ? { type } : {}), ...(init ? { init } : {}) };
    }
    if (this.is("_") && this.peek().text === "=") {
      this.i += 2;
      return { kind: "Assign", op: "=", lhs: "_", rhs: this.expr(), pos };
    }
    const lhs = this.unary();
    if (this.is("++") || this.is("--")) {
      const op = this.toks[this.i++]!.text as "++" | "--";
      return { kind: "IncDec", op, lhs, pos };
    }
    // `>>=` arrives as three tokens (see lex.ts)
    if (this.is(">") && this.adjacent(1, ">") && this.adjacent(2, "=")) {
      this.i += 3;
      return { kind: "Assign", op: ">>=", lhs, rhs: this.expr(), pos };
    }
    for (const op of ["=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<="]) {
      if (this.accept(op)) return { kind: "Assign", op, lhs, rhs: this.expr(), pos };
    }
    if (lhs.kind === "Call") return { kind: "Call", call: lhs, pos };
    return this.fail("expected a statement");
  }

  /** Token `n` ahead is `text` and follows its predecessor without a gap. */
  private adjacent(n: number, text: string): boolean {
    const t = this.peek(n), before = this.peek(n - 1);
    return t.kind === "punct" && t.text === text && t.pos === before.end;
  }

  // ── expressions ────────────────────────────────────────────────────

  private expr(minPrecedence = 1): ExprAst {
    let lhs = this.unary();
    for (;;) {
      const op = this.binaryOp();
      if (op === undefined) return lhs;
      const prec = BINARY_PRECEDENCE[op.text]!;
      if (prec < minPrecedence) return lhs;
      this.i += op.tokens;
      const rhs = this.expr(prec + 1);
      lhs = { kind: "Binary", op: op.text, lhs, rhs, pos: lhs.pos };
    }
  }

  /** The binary operator at the cursor, `>`-compounds put together again. */
  private binaryOp(): { text: string; tokens: number } | undefined {
    const t = this.tok;
    if (t.kind !== "punct") return undefined;
    if (t.text === ">") {
      if (this.adjacent(1, ">")) return this.adjacent(2, "=") ? undefined : { text: ">>", tokens: 2 };
      if (this.adjacent(1, "=")) return { text: ">=", tokens: 2 };
      return { text: ">", tokens: 1 };
    }
    return t.text in BINARY_PRECEDENCE ? { text: t.text, tokens: 1 } : undefined;
  }

  private unary(): ExprAst {
    const t = this.tok;
    if (t.kind === "punct" && (t.text === "-" || t.text === "!" || t.text === "~" || t.text === "&" || t.text === "*")) {
      this.i++;
      return { kind: "Unary", op: t.text, value: this.unary(), pos: t.pos };
    }
    // `--x` is two negations, `&&x` two address-ofs; neither is in the corpus,
    // and the lexer's `--` / `&&` here would be a statement or an operator.
    return this.postfix(this.primary());
  }

  private postfix(e: ExprAst): ExprAst {
    for (;;) {
      if (this.accept("[")) {
        const index = this.expr();
        this.expect("]");
        e = { kind: "Index", value: e, index, pos: e.pos };
      } else if (this.is(".")) {
        this.i++;
        e = { kind: "Member", value: e, name: this.ident().text, pos: e.pos };
      } else return e;
    }
  }

  private primary(): ExprAst {
    const t = this.tok;
    if (t.kind === "number") {
      this.i++;
      return { kind: "Num", text: t.text, pos: t.pos };
    }
    if (this.accept("(")) {
      const e = this.expr();
      this.expect(")");
      return e;
    }
    if (t.kind === "ident") {
      this.i++;
      if (t.text === "true" || t.text === "false") return { kind: "Bool", value: t.text === "true", pos: t.pos };
      const templated = this.is("<") && TEMPLATED.test(t.text);
      const args = templated ? this.templateArgs() : [];
      if (this.accept("(")) {
        const callArgs: ExprAst[] = [];
        while (!this.is(")")) {
          callArgs.push(this.expr());
          if (!this.accept(",")) break;
        }
        this.expect(")");
        return { kind: "Call", callee: { name: t.text, args, pos: t.pos }, args: callArgs, pos: t.pos };
      }
      if (templated) this.fail("a type is not a value", t.pos);
      return { kind: "Ident", name: t.text, pos: t.pos };
    }
    return this.fail(`expected an expression, found '${t.text || "end of input"}'`);
  }
}
