import { describe, expect, it } from "vitest";
import { parseSse } from "./api";
import { formatValue, stageLabel } from "./format";

describe("parseSse", () => {
  it("returns complete events and keeps the unfinished tail", () => {
    const { events, rest } = parseSse('event: stage\ndata: {"stage":"retrieve"}\n\nevent: res');
    expect(events).toEqual([{ event: "stage", data: { stage: "retrieve" } }]);
    expect(rest).toBe("event: res");
  });
});

describe("formatting", () => {
  it("formats answers", () => {
    expect(formatValue(394328000000)).toBe("394,328,000,000");
    expect(formatValue("N/A")).toBe("No verified answer");
    expect(formatValue(false)).toBe("No");
    expect(stageLabel({ stage: "hop", detail: "net sales" })).toBe("Following a lead: net sales");
  });
});
