/**
 * Unified registry of all 21 bespoke conceptual & architectural SVG diagrams.
 */
import { DIAGRAMS_01_11 } from "./diagrams-01-11.mjs";
import { DIAGRAMS_12_21 } from "./diagrams-12-21.mjs";

export const DIAGRAMS = {
  ...DIAGRAMS_01_11,
  ...DIAGRAMS_12_21,
};
