import { expect, test } from "vitest";
import { matches, art, pct } from "./store";
const p = { id: 0, name: "金冠苹果", en: "Golden-Delicious", parent: 0 };
test("matches Chinese and English labels", () => {
  expect(matches(p, "苹果")).toBe(true);
  expect(matches(p, "GOLDEN delicious")).toBe(true);
  expect(matches(p, "梨")).toBe(false);
});
test("coarse and fine art never share namespace", () => {
  expect(art(0)).toBe("/art/fine0.svg");
  expect(art(0, true)).toBe("/art/coarse0.svg");
});
test("zero and calibrated display", () => {
  expect(pct(0)).toBe("0.0%");
  expect(pct(0.725)).toBe("72.5%");
});
