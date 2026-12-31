import type { Locator, Page } from "@playwright/test";

/** Window sizes in CSS pixels. */
export const WINDOWS = {
  desktop: { width: 1440, height: 900 },
  tablet: { width: 820, height: 1180 },
  phone: { width: 390, height: 844 },
  "phone on its side": { width: 844, height: 390 },
  // What a 1280 × 1024 window leaves the page at 200% and 400% zoom. Text size
  // relative to the window is the same; the browser's own zoom is not used.
  "zoom 200%": { width: 640, height: 512 },
  "zoom 400%": { width: 320, height: 256 },
} as const;
export type WindowName = keyof typeof WINDOWS;
export const WINDOW_NAMES = Object.keys(WINDOWS) as WindowName[];

/**
 * What makes the page or its content scroll sideways. Empty if nothing does.
 * It describes the elements that stick out, so that a failure explains itself.
 */
export function sidewaysOverflow(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const found: string[] = [];
    for (const [name, area] of [
      ["page", document.documentElement],
      ["content", document.getElementById("main-content")],
    ] as const) {
      if (area === null) {
        found.push(`${name}: missing`);
        continue;
      }
      if (area.scrollWidth <= area.clientWidth) continue;
      found.push(
        `${name}: ${String(area.scrollWidth)} in ${String(area.clientWidth)}`,
      );
      const edge = area.getBoundingClientRect().left + area.clientWidth;
      for (const element of area.querySelectorAll("*")) {
        const { right } = element.getBoundingClientRect();
        if (right > edge + 0.5) {
          found.push(
            `${element.tagName} ends at ${String(right)}: ${element.textContent.slice(0, 40)}`,
          );
        }
      }
    }
    return found;
  });
}

/** Whether an element is entirely inside what the user can see of the content. */
export function isInView(locator: Locator): Promise<boolean> {
  return locator.evaluate((element) => {
    const area = document
      .getElementById("main-content")
      ?.getBoundingClientRect();
    const { top, bottom } = element.getBoundingClientRect();
    return (
      top >= Math.max(area?.top ?? 0, 0) - 1 &&
      bottom <= Math.min(area?.bottom ?? Infinity, window.innerHeight) + 1
    );
  });
}

/** The distance from the window's top. */
export function topOf(locator: Locator): Promise<number> {
  return locator.evaluate((e) => Math.round(e.getBoundingClientRect().top));
}

export interface FocusOutline {
  style: string;
  width: number;
  /** Against the first opaque background around the element. */
  contrast: number;
}

/** The outline that marks an element as focused, as the browser computes it. */
export function focusOutline(locator: Locator): Promise<FocusOutline> {
  return locator.evaluate((element) => {
    const context = document.createElement("canvas").getContext("2d");
    if (context === null) throw new Error("No canvas");
    const pixel = (color: string) => {
      context.clearRect(0, 0, 1, 1);
      context.fillStyle = color;
      context.fillRect(0, 0, 1, 1);
      return Array.from(context.getImageData(0, 0, 1, 1).data);
    };
    // WCAG 2 relative luminance.
    const luminance = (color: string) => {
      const [r = 0, g = 0, b = 0] = pixel(color).map((value) => {
        const part = value / 255;
        return part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const style = getComputedStyle(element);
    // An outline inside the element is seen against its own background.
    let behind =
      parseFloat(style.outlineOffset) < 0 ? element : element.parentElement;
    while (
      behind !== null &&
      pixel(getComputedStyle(behind).backgroundColor)[3] !== 255
    ) {
      behind = behind.parentElement;
    }
    const background =
      behind === null ? "white" : getComputedStyle(behind).backgroundColor;
    const [a, b] = [luminance(style.outlineColor), luminance(background)];
    return {
      style: style.outlineStyle,
      width: parseFloat(style.outlineWidth),
      contrast: (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05),
    };
  });
}
