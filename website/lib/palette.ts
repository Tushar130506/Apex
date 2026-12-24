/**
 * The site's tokens (app/tokens.css, from design/design-model.yaml) as numbers
 * for three.js, which cannot read CSS colours. Keep the two in step: each
 * value is the sRGB form of the OKLCH token named beside it.
 */
export const PALETTE = {
  /** --color-paper-deep, the 3D stage */
  stage: 0x030e09,
  /** --color-paper */
  paper: 0x06150f,
  /** --color-paper-2 */
  raised: 0x0d1f17,
  /** --color-paper-3 */
  well: 0x172821,
  /** --color-rule */
  rule: 0x293a32,
  /** --color-rule-strong */
  ruleStrong: 0x616c63,
  /** --color-ink */
  ink: 0xedebe2,
  /** --color-muted */
  muted: 0xa9aca2,
  /** --color-accent, soft-compound red */
  soft: 0xe5564a,
  /** --color-medium, medium-compound yellow */
  medium: 0xedcc48,
  /** --color-hard, hard-compound white */
  hard: 0xedebe2,
  /** --color-inter, intermediate green */
  inter: 0x5bbd74,
  /** car materials: carbon fibre, tyre rubber, wheel metal, visor */
  carbon: 0x0c100e,
  rubber: 0x101211,
  metal: 0x2c312f,
  visor: 0x050706,
  /** sky and ground for hemisphere light: warm ivory above, deep green below */
  sky: 0xf4efe2,
  ground: 0x030e09,
} as const;

/** The same colours as CSS strings, for canvas text and SVG fallbacks. */
export const css = (n: number) => `#${n.toString(16).padStart(6, "0")}`;
