/* 科研助手 · 轻量 markdown + 公式渲染（零依赖、可离线）
 *
 * 为什么不引 KaTeX/MathJax:
 *   本地测试台没有构建链, 也不该为一个渲染器去拉 300KB JS + 一组 woff2 字体;
 *   CDN 在国内还常常连不上, 连不上就整段公式退化成源码。
 * 这里做的是"够用"的子集:
 *   - markdown: 标题 / 段落 / 列表(两级) / 表格 / 引用 / 代码块 / 行内代码 /
 *     加粗 / 斜体 / 链接 / 分割线;
 *   - 公式: $…$、$$…$$、\(…\)、\[…\] → **MathML**, 交给浏览器原生排版
 *     (Edge/Chrome 109+ 内置, Windows 自带 Cambria Math, 不用字体文件);
 *   - 不认识的命令原样输出成 \foo, 解析失败整体退回源码, 绝不白屏。
 * 浏览器里挂到 window.MD; node 里走 module.exports。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.MD = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /* ===================== 基础 ===================== */
  const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  const escapeHtml = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ESC[c]);

  /* ===================== TeX → MathML ===================== */
  // 希腊字母与常用符号: 命令 -> 字符
  const SYMBOLS = {
    // 小写希腊
    alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ϵ',
    varepsilon: 'ε', zeta: 'ζ', eta: 'η', theta: 'θ', vartheta: 'ϑ',
    iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ',
    pi: 'π', varpi: 'ϖ', rho: 'ρ', varrho: 'ϱ', sigma: 'σ', varsigma: 'ς',
    tau: 'τ', upsilon: 'υ', phi: 'ϕ', varphi: 'φ', chi: 'χ', psi: 'ψ',
    omega: 'ω',
    // 大写希腊
    Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π',
    Sigma: 'Σ', Upsilon: 'Υ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
    // 关系 / 运算
    cdot: '·', times: '×', div: '÷', pm: '±', mp: '∓', ast: '∗',
    star: '⋆', circ: '∘', bullet: '•', oplus: '⊕', otimes: '⊗',
    leq: '≤', le: '≤', leqslant: '≤', geq: '≥', ge: '≥', geqslant: '≥',
    neq: '≠', ne: '≠', approx: '≈', equiv: '≡', sim: '∼', simeq: '≃',
    propto: '∝', ll: '≪', gg: '≫', infty: '∞', partial: '∂', nabla: '∇',
    in: '∈', notin: '∉', ni: '∋', subset: '⊂', subseteq: '⊆',
    supset: '⊃', supseteq: '⊇', cup: '∪', cap: '∩', setminus: '∖',
    emptyset: '∅', varnothing: '∅', forall: '∀', exists: '∃', neg: '¬',
    land: '∧', lor: '∨', implies: '⟹', iff: '⟺',
    to: '→', rightarrow: '→', leftarrow: '←', Rightarrow: '⇒',
    Leftarrow: '⇐', leftrightarrow: '↔', Leftrightarrow: '⇔',
    mapsto: '↦', uparrow: '↑', downarrow: '↓', updownarrow: '↕',
    ldots: '…', cdots: '⋯', dots: '…', vdots: '⋮', ddots: '⋱',
    prime: '′', hbar: 'ℏ', ell: 'ℓ', Re: 'ℜ', Im: 'ℑ', aleph: 'ℵ',
    angle: '∠', perp: '⊥', parallel: '∥', therefore: '∴', because: '∵',
    langle: '⟨', rangle: '⟩', lfloor: '⌊', rfloor: '⌋',
    lceil: '⌈', rceil: '⌉', backslash: '\\',
    // 转义字符(\% \& \_ …)
    '%': '%', '&': '&', '_': '_', '#': '#', '$': '$', '{': '{', '}': '}',
  };
  // 这些是"算子", 用 <mo> 排; 其余希腊字母用 <mi>
  const OPERATOR_MO = new Set([
    'cdot', 'times', 'div', 'pm', 'mp', 'ast', 'star', 'circ', 'bullet',
    'oplus', 'otimes', 'leq', 'le', 'leqslant', 'geq', 'ge', 'geqslant',
    'neq', 'ne', 'approx', 'equiv', 'sim', 'simeq', 'propto', 'll', 'gg',
    'infty', 'partial', 'nabla', 'in', 'notin', 'ni', 'subset', 'subseteq',
    'supset', 'supseteq', 'cup', 'cap', 'setminus', 'emptyset', 'varnothing',
    'forall', 'exists', 'neg', 'land', 'lor', 'implies', 'iff', 'to',
    'rightarrow', 'leftarrow', 'Rightarrow', 'Leftarrow', 'leftrightarrow',
    'Leftrightarrow', 'mapsto', 'uparrow', 'downarrow', 'updownarrow',
    'ldots', 'cdots', 'dots', 'vdots', 'ddots', 'prime', 'angle', 'perp',
    'parallel', 'therefore', 'because', 'langle', 'rangle', 'lfloor',
    'rfloor', 'lceil', 'rceil', 'backslash', '%', '&', '_', '#', '$',
    '{', '}',
  ]);
  const BIG_OP = {
    sum: '∑', prod: '∏', coprod: '∐', int: '∫', iint: '∬', iiint: '∭',
    oint: '∮', bigcup: '⋃', bigcap: '⋂', bigoplus: '⨁', bigotimes: '⨂',
  };
  const FUNC = new Set(['log', 'ln', 'lg', 'exp', 'sin', 'cos', 'tan', 'cot',
    'arcsin', 'arccos', 'arctan', 'sinh', 'cosh', 'tanh', 'max', 'min',
    'sup', 'inf', 'lim', 'limsup', 'liminf', 'det', 'dim', 'ker', 'deg',
    'gcd', 'arg', 'Pr', 'mod']);
  const BB = {  // 双线体: \mathbb{R} -> ℝ
    R: 'ℝ', N: 'ℕ', Z: 'ℤ', Q: 'ℚ', C: 'ℂ', P: 'ℙ', E: '𝔼', H: 'ℍ',
    F: '𝔽', A: '𝔸', B: '𝔹', D: '𝔻', G: '𝔾', I: '𝕀', J: '𝕁', K: '𝕂',
    L: '𝕃', M: '𝕄', O: '𝕆', S: '𝕊', T: '𝕋', U: '𝕌', V: '𝕍', W: '𝕎',
    X: '𝕏', Y: '𝕐',
  };
  const CAL = {  // 花体: \mathcal{R} -> ℛ
    B: 'ℬ', E: 'ℰ', F: 'ℱ', H: 'ℋ', I: 'ℐ', L: 'ℒ', M: 'ℳ', R: 'ℛ',
    e: 'ℯ', g: 'ℊ', o: 'ℴ',
  };
  const ACCENTS = {
    hat: '^', widehat: '^', bar: '¯', overline: '‾', tilde: '~',
    widetilde: '~', dot: '˙', ddot: '¨', vec: '→', check: 'ˇ',
    breve: '˘', acute: '´', grave: '`',
  };
  const SPACES = { ',': '0.167em', ':': '0.222em', ';': '0.278em',
    '!': '-0.167em', ' ': '0.25em', quad: '1em', qquad: '2em',
    enspace: '0.5em', thinspace: '0.167em' };

  // ---- 词法 ----
  function tokenize(src) {
    const out = [];
    let i = 0;
    while (i < src.length) {
      const c = src[i];
      if (c === '\\') {
        const m = /^\\([a-zA-Z]+)\*?/.exec(src.slice(i));
        if (m) { out.push({ t: 'cmd', v: m[1] }); i += m[0].length; }
        else { out.push({ t: 'cmd', v: src[i + 1] || '' }); i += 2; }
      } else if (c === '{' || c === '}') { out.push({ t: c }); i += 1; }
      else if (c === '^' || c === '_') { out.push({ t: c }); i += 1; }
      else if (c === '&') { out.push({ t: '&' }); i += 1; }
      else if (/\s/.test(c)) { out.push({ t: 'sp' }); i += 1; }
      else if (/[0-9]/.test(c)) {
        let j = i;
        while (j < src.length && /[0-9.]/.test(src[j])) j += 1;
        out.push({ t: 'num', v: src.slice(i, j) });
        i = j;
      } else { out.push({ t: 'chr', v: c }); i += 1; }
    }
    return out;
  }

  const mo = (s, attrs) => `<mo${attrs ? ' ' + attrs : ''}>${escapeHtml(s)}</mo>`;
  const mi = (s, variant) =>
    `<mi${variant ? ` mathvariant="${variant}"` : ''}>${escapeHtml(s)}</mi>`;
  const mn = (s) => `<mn>${escapeHtml(s)}</mn>`;

  // ---- 语法 ----
  function Parser(tokens) {
    this.t = tokens;
    this.i = 0;
  }

  Parser.prototype.peek = function () { return this.t[this.i]; };
  Parser.prototype.next = function () { return this.t[this.i++]; };

  // 读一个 {…} 里的原始文本(用于 \begin{env} / \end{env})
  Parser.prototype.rawGroup = function () {
    const tok = this.next();
    if (!tok || tok.t !== '{') return '';
    let s = '';
    while (this.i < this.t.length) {
      const t = this.next();
      if (t.t === '}') break;
      if (t.t === 'chr' || t.t === 'num') s += t.v;
      else if (t.t === 'cmd') s += '\\' + t.v;
    }
    return s;
  };

  Parser.prototype.parseArg = function () {
    const tok = this.next();
    if (!tok) return '';
    if (tok.t === '{') {
      const inner = this.parseRow(true);
      if (this.peek() && this.peek().t === '}') this.next();
      return `<mrow>${inner}</mrow>`;
    }
    return this.atom(tok);
  };

  Parser.prototype.parseRow = function (inGroup) {
    const items = [];
    while (this.i < this.t.length) {
      const tok = this.peek();
      if (tok.t === '}') {
        if (inGroup) break;
        this.next();                       // 游离的 }
        continue;
      }
      if (tok.t === '&' || (tok.t === 'cmd' && tok.v === '\\')) break;
      if (tok.t === '^' || tok.t === '_') {
        this.next();
        this.attach(items, tok.t, this.parseArg());
        continue;
      }
      this.next();
      const h = this.atom(tok);
      if (h) items.push({ h, sub: null, sup: null });
    }
    return renderItems(items);
  };

  Parser.prototype.attach = function (items, kind, arg) {
    const last = items[items.length - 1];
    if (last && (kind === '_' ? !last.sub : !last.sup)) {
      if (kind === '_') last.sub = arg; else last.sup = arg;
      return;
    }
    items.push({ h: '', sub: kind === '_' ? arg : null,
                 sup: kind === '^' ? arg : null });
  };

  function renderItems(items) {
    return items.map((o) => {
      const base = o.h || '<mrow></mrow>';
      if (o.sub && o.sup) return `<msubsup>${base}${o.sub}${o.sup}</msubsup>`;
      if (o.sub) return `<msub>${base}${o.sub}</msub>`;
      if (o.sup) return `<msup>${base}${o.sup}</msup>`;
      return base;
    }).join('');
  }

  // 单个 token 变成 MathML
  Parser.prototype.atom = function (tok) {
    if (tok.t === 'num') return mn(tok.v);
    if (tok.t === 'chr') {
      const c = tok.v;
      if (/[A-Za-z]/.test(c)) return mi(c);
      if (c === '<') return mo('<');
      if (c === '>') return mo('>');
      if (c === '&') return mo('&');
      if (/[\u4e00-\u9fff]/.test(c)) return `<mtext>${escapeHtml(c)}</mtext>`;
      if (c === '~') return mo(' ');
      return mo(c);
    }
    if (tok.t === '{') {
      const inner = this.parseRow(true);
      if (this.peek() && this.peek().t === '}') this.next();
      return `<mrow>${inner}</mrow>`;
    }
    if (tok.t === 'cmd') return this.command(tok.v);
    return '';
  };

  Parser.prototype.command = function (name) {
    // 间距
    if (SPACES[name] !== undefined) {
      return `<mspace width="${SPACES[name]}"></mspace>`;
    }
    // 大算子
    if (BIG_OP[name]) return mo(BIG_OP[name], 'largeop="true"');
    // 函数名
    if (FUNC.has(name)) return `<mi mathvariant="normal">${escapeHtml(name)}</mi>`;
    // 常用符号
    if (SYMBOLS[name] !== undefined) {
      const ch = SYMBOLS[name];
      return OPERATOR_MO.has(name) ? mo(ch) : mi(ch);
    }
    switch (name) {
      case 'frac': case 'dfrac': case 'tfrac': case 'cfrac': {
        const a = this.parseArg();
        const b = this.parseArg();
        return `<mfrac>${a}${b}</mfrac>`;
      }
      case 'sqrt': {
        let deg = '';
        // \sqrt[3]{x}
        if (this.peek() && this.peek().t === 'chr' && this.peek().v === '[') {
          this.next();
          const idx = [];
          while (this.i < this.t.length) {
            const t = this.peek();
            if (t.t === 'chr' && t.v === ']') { this.next(); break; }
            this.next();
            const h = this.atom(t);
            if (h) idx.push({ h, sub: null, sup: null });
          }
          deg = renderItems(idx);
        }
        const body = this.parseArg();
        return deg ? `<mroot>${body}<mrow>${deg}</mrow></mroot>`
          : `<msqrt>${body}</msqrt>`;
      }
      case 'text': case 'textrm': case 'mbox': case 'operatorname': {
        const tok = this.next();
        let raw = '';
        if (tok && tok.t === '{') {
          let depth = 1;
          while (this.i < this.t.length && depth > 0) {
            const t = this.next();
            if (t.t === '{') depth += 1;
            else if (t.t === '}') depth -= 1;
            if (depth > 0) {
              if (t.t === 'sp') raw += ' ';
              else if (t.t === 'cmd') raw += '\\' + t.v;
              else if (t.v !== undefined) raw += t.v;
              else raw += t.t;
            }
          }
        } else if (tok) {
          raw = tok.v || '';
        }
        return `<mtext>${escapeHtml(raw)}</mtext>`;
      }
      case 'mathrm': case 'mathbf': case 'mathit': case 'mathsf':
      case 'mathtt': case 'boldsymbol': case 'bm': {
        const variant = { mathrm: 'normal', mathbf: 'bold', mathit: 'italic',
          mathsf: 'sans-serif', mathtt: 'monospace', boldsymbol: 'bold',
          bm: 'bold' }[name];
        const inner = this.parseArg();
        return `<mstyle mathvariant="${variant}">${inner}</mstyle>`;
      }
      case 'mathbb': {
        const tok = this.next();
        let raw = '';
        if (tok && tok.t === '{') {
          while (this.i < this.t.length) {
            const t = this.next();
            if (t.t === '}') break;
            if (t.t === 'cmd') raw += '\\' + t.v;
            else if (t.v !== undefined) raw += t.v;
          }
        } else if (tok) raw = tok.v || '';
        const mapped = raw.split('').map((ch) => BB[ch] || ch).join('');
        return `<mi mathvariant="double-struck">${escapeHtml(mapped)}</mi>`;
      }
      case 'mathcal': {
        const tok = this.next();
        let raw = '';
        if (tok && tok.t === '{') {
          while (this.i < this.t.length) {
            const t = this.next();
            if (t.t === '}') break;
            if (t.v !== undefined) raw += t.v;
          }
        } else if (tok) raw = tok.v || '';
        const mapped = raw.split('').map((ch) => CAL[ch] || ch).join('');
        return `<mi mathvariant="script">${escapeHtml(mapped)}</mi>`;
      }
      case 'left': case 'right': case 'big': case 'Big': case 'bigl':
      case 'bigr': case 'Bigl': case 'Bigr': case 'middle': {
        const tok = this.next();
        if (!tok) return '';
        if (tok.t === 'chr' && tok.v === '.') return '';
        if (tok.t === 'cmd' && tok.v === '|') return mo('‖');
        if (tok.t === 'cmd') return this.command(tok.v);
        return mo(tok.v);
      }
      case 'begin': return this.environment();
      case 'end': {
        this.rawGroup();                   // 不该走到这里; 兜底吞掉
        return '';
      }
      case 'hat': case 'widehat': case 'bar': case 'overline':
      case 'tilde': case 'widetilde': case 'dot': case 'ddot':
      case 'vec': case 'check': case 'breve': case 'acute': case 'grave': {
        const body = this.parseArg();
        const mark = ACCENTS[name];
        return `<mover accent="true">${body}<mo>${escapeHtml(mark)}</mo></mover>`;
      }
      case 'underline': {
        const body = this.parseArg();
        return `<munder accentunder="true">${body}<mo>_</mo></munder>`;
      }
      case 'overset': {
        const top = this.parseArg();
        const base = this.parseArg();
        return `<mover>${base}${top}</mover>`;
      }
      case 'underset': {
        const bot = this.parseArg();
        const base = this.parseArg();
        return `<munder>${base}${bot}</munder>`;
      }
      case '\\': return '';
      default:
        // 不认识的命令: 原样显示, 别丢信息
        return `<mtext mathcolor="#e2b341">${escapeHtml('\\' + name)}</mtext>`;
    }
  };

  // \begin{aligned} a &= b \\ c &= d \end{...}
  Parser.prototype.environment = function () {
    const name = this.rawGroup();
    const start = this.i;
    let depth = 0;
    let endAt = -1;
    for (let j = start; j < this.t.length; j += 1) {
      const tk = this.t[j];
      if (tk.t === 'cmd' && tk.v === 'begin') depth += 1;
      else if (tk.t === 'cmd' && tk.v === 'end') {
        if (depth === 0) { endAt = j; break; }
        depth -= 1;
      }
    }
    if (endAt < 0) endAt = this.t.length;
    const body = this.t.slice(start, endAt);
    // 跳过 \end{name}
    this.i = endAt;
    if (this.peek() && this.peek().t === 'cmd' && this.peek().v === 'end') {
      this.next();
      this.rawGroup();
    }

    const rows = [];
    let cell = [];
    for (let k = 0; k < body.length; k += 1) {
      const tk = body[k];
      if (tk.t === 'cmd' && tk.v === '\\') { rows.push(cell); cell = []; continue; }
      cell.push(tk);
    }
    if (cell.length) rows.push(cell);

    const table = rows.map((tokens) => {
      const cells = [];
      let cur = [];
      tokens.forEach((tk) => {
        if (tk.t === '&') { cells.push(cur); cur = []; } else cur.push(tk);
      });
      cells.push(cur);
      const tds = cells.map((ct) => {
        const p = new Parser(ct);
        return `<mtd><mrow>${p.parseRow(false)}</mrow></mtd>`;
      }).join('');
      return `<mtr>${tds}</mtr>`;
    }).join('');

    const isAligned = /aligned|align|gathered|gather|split|array/.test(name);
    const tableAttrs = isAligned ? ' columnalign="right left"' : '';
    const mt = `<mtable${tableAttrs}>${table}</mtable>`;
    if (name === 'cases') {
      return `<mrow><mo>{</mo>${mt}</mrow>`;
    }
    if (name === 'pmatrix') return `<mrow><mo>(</mo>${mt}<mo>)</mo></mrow>`;
    if (name === 'bmatrix') return `<mrow><mo>[</mo>${mt}<mo>]</mo></mrow>`;
    if (name === 'vmatrix') return `<mrow><mo>|</mo>${mt}<mo>|</mo></mrow>`;
    return mt;
  };

  /**
   * TeX -> MathML 字符串; 解析失败返回 null(调用方退回源码)。
   * display=true 时输出块级公式。
   */
  function texToMathML(tex, display) {
    const src = String(tex || '').trim();
    if (!src) return null;
    try {
      const tokens = tokenize(src);
      if (tokens.length > 4000) return null;
      const p = new Parser(tokens);
      const body = p.parseRow(false);
      if (!body) return null;
      const mode = display ? 'block' : 'inline';
      return `<math xmlns="http://www.w3.org/1998/Math/MathML" display="${mode}">`
        + `<mrow>${body}</mrow></math>`;
    } catch (e) {
      return null;
    }
  }

  /* ===================== Markdown ===================== */
  // 围栏必须独占行首(最多 3 空格缩进), 否则正文里的 ``` 会被误当代码块
  const FENCE = /^ {0,3}```([\w+#.-]*)[ \t]*\n([\s\S]*?)^ {0,3}```[ \t]*$/gm;
  const INLINE_CODE = /`([^`\n]+)`/g;

  // 行内公式的最小可信度: 含中文又没有反斜杠的, 基本是"价格 $5 与 $6"这类
  // 货币符号, 不是公式 —— 宁可显示原文, 也不要把句子吞进 <math>。
  function plausibleInlineMath(tex) {
    if (/[\u4e00-\u9fff]/.test(tex) && tex.indexOf('\\') < 0) return false;
    return true;
  }

  // 用 span + display:block, 这样即使块级公式落在段落里也不会产生非法嵌套
  function mathBlock(tex) {
    const html = texToMathML(tex, true);
    if (!html) return `<span class="math-raw">${escapeHtml('$$' + tex + '$$')}</span>`;
    return `<span class="md-mathblock">${html}</span>`;
  }

  function mathInline(tex) {
    const html = texToMathML(tex, false);
    if (!html) return `<span class="math-raw">${escapeHtml('$' + tex + '$')}</span>`;
    return html;
  }

  // 行内: 先转义, 再处理链接/加粗/斜体, 最后还原占位符
  function inline(text, store) {
    let t = escapeHtml(text);
    t = t.replace(/\[([^\]\n]{1,120})\]\((https?:[^)\s]+)\)/g,
      (m, label, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`);
    t = t.replace(/\*\*([^*\n]{1,200})\*\*/g, '<strong>$1</strong>');
    t = t.replace(/(?<!\*)\*([^*\n]{1,200})\*(?!\*)/g, '<em>$1</em>');
    t = t.replace(/~~([^~\n]{1,200})~~/g, '<del>$1</del>');
    t = t.replace(/\u0000(\d+)\u0000/g, (m, n) => store[+n] ?? '');
    return t;
  }

  function isBlockStart(line) {
    return /^\s{0,3}(#{1,6})\s+/.test(line)
      || /^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$/.test(line)
      || /^\s{0,3}>\s?/.test(line)
      || /^\s*([-*+]|\d{1,3}[.)])\s+/.test(line)
      || /^\s*\|.*\|\s*$/.test(line)
      || /^\u0000\d+\u0000$/.test(line.trim());
  }

  function renderBlocks(lines, store) {
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i += 1; continue; }

      // 独立成块的公式占位符
      if (/^\u0000\d+\u0000$/.test(line.trim())) {
        out.push(inline(line.trim(), store));
        i += 1;
        continue;
      }
      // 标题
      let m = /^\s{0,3}(#{1,6})\s+(.*)$/.exec(line);
      if (m) {
        const lv = Math.min(m[1].length + 2, 6);
        out.push(`<h${lv}>${inline(m[2].trim(), store)}</h${lv}>`);
        i += 1;
        continue;
      }
      // 分割线
      if (/^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
        out.push('<hr>');
        i += 1;
        continue;
      }
      // 引用
      if (/^\s{0,3}>\s?/.test(line)) {
        const buf = [];
        while (i < lines.length && /^\s{0,3}>\s?/.test(lines[i])) {
          buf.push(lines[i].replace(/^\s{0,3}>\s?/, ''));
          i += 1;
        }
        out.push(`<blockquote>${buf.map((b) => inline(b, store)).join('<br>')}</blockquote>`);
        continue;
      }
      // 表格
      if (/^\s*\|.*\|\s*$/.test(line)) {
        const t = renderTable(lines, i, store);
        if (t) { out.push(t.html); i = t.next; continue; }
      }
      // 列表
      if (/^\s*([-*+]|\d{1,3}[.)])\s+/.test(line)) {
        const l = renderList(lines, i, store);
        out.push(l.html);
        i = l.next;
        continue;
      }
      // 段落
      const buf = [line];
      i += 1;
      while (i < lines.length && lines[i].trim() && !isBlockStart(lines[i])) {
        buf.push(lines[i]);
        i += 1;
      }
      out.push(`<p>${buf.map((b) => inline(b, store)).join('<br>')}</p>`);
    }
    return out.join('');
  }

  function cellsOf(row) {
    return row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|')
      .map((c) => c.trim());
  }

  function renderTable(lines, start, store) {
    const rows = [];
    let i = start;
    while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) {
      rows.push(lines[i]);
      i += 1;
    }
    if (rows.length < 2) return null;
    const sep = cellsOf(rows[1]);
    if (!sep.length || !sep.every((c) => /^:?-{2,}:?$/.test(c))) return null;
    const head = cellsOf(rows[0]);
    const body = rows.slice(2).map(cellsOf);
    const th = head.map((c) => `<th>${inline(c, store)}</th>`).join('');
    const trs = body.map((cells) => '<tr>'
      + head.map((_, k) => `<td>${inline(cells[k] || '', store)}</td>`).join('')
      + '</tr>').join('');
    return { html: `<table><thead><tr>${th}</tr></thead><tbody>${trs}</tbody></table>`,
             next: i };
  }

  function renderList(lines, start, store) {
    const first = /^(\s*)([-*+]|\d{1,3}[.)])\s+/.exec(lines[start]);
    const baseIndent = first ? first[1].length : 0;
    const ordered = first ? /\d/.test(first[2]) : false;
    const items = [];
    let i = start;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        // 空行后如果还是列表项/缩进内容, 继续; 否则结束
        const nxt = lines[i + 1] || '';
        if (/^\s*([-*+]|\d{1,3}[.)])\s+/.test(nxt)) { i += 1; continue; }
        break;
      }
      const m = /^(\s*)([-*+]|\d{1,3}[.)])\s+(.*)$/.exec(line);
      if (!m) break;
      const indent = m[1].length;
      // 换了记号类型(有序 <-> 无序)就是另一个列表, 不能并进同一个 <ul>
      if (/\d/.test(m[2]) !== ordered) break;
      if (indent < baseIndent) break;
      if (indent > baseIndent) {
        const sub = renderList(lines, i, store);
        if (!sub || sub.next <= i) break;
        if (items.length) items[items.length - 1].sub += sub.html;
        else items.push({ text: '', sub: sub.html });
        i = sub.next;
        continue;
      }
      items.push({ text: m[3], sub: '' });
      i += 1;
    }
    const tag = ordered ? 'ol' : 'ul';
    const html = `<${tag}>` + items.map((it) =>
      `<li>${inline(it.text, store)}${it.sub}</li>`).join('') + `</${tag}>`;
    return { html, next: i };
  }

  /**
   * 渲染 markdown+公式。返回 HTML 字符串(已转义, 可安全 innerHTML)。
   */
  function render(text, opts) {
    const src = String(text ?? '').replace(/\r\n?/g, '\n');
    const store = [];
    const hold = (html) => { store.push(html); return `\u0000${store.length - 1}\u0000`; };

    let s = src;
    // 1) 代码块(必须先于公式: 代码里可能就有 $)
    s = s.replace(FENCE, (m, lang, code) => hold(
      `<pre class="md-code"><code>${escapeHtml(code.replace(/\n$/, ''))}</code></pre>`));
    // 2) 行内代码
    s = s.replace(INLINE_CODE, (m, code) => hold(
      `<code class="md-inline">${escapeHtml(code)}</code>`));
    // 3) 块级公式 $$…$$ / \[…\]
    s = s.replace(/\$\$([\s\S]+?)\$\$/g, (m, tex) => hold(mathBlock(tex)));
    s = s.replace(/\\\[([\s\S]+?)\\\]/g, (m, tex) => hold(mathBlock(tex)));
    // 4) 行内公式 \(…\) / $…$
    s = s.replace(/\\\(([\s\S]+?)\\\)/g, (m, tex) => hold(mathInline(tex)));
    s = s.replace(/\$([^$\n]+?)\$/g, (m, tex) =>
      (plausibleInlineMath(tex) ? hold(mathInline(tex)) : m));

    const html = renderBlocks(s.split('\n'), store);
    return `<div class="md">${html}</div>`;
  }

  return { render, texToMathML, escapeHtml };
});
