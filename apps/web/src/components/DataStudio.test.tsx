import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { engine } from "../test/fixtures";
import { calls, deferred, setTauri } from "../test/tauri";
import { DataStudio } from "./DataStudio";

const GOOD = '{"instruction":"a","output":"b"}';
const TYPO = '{"instruction":"Summarize  this","outptu":"hand-written answer"}';
const EMPTY = '{"instruction":"","output":"x"}';

const editor = () => screen.getByRole("textbox", { name: /Author rows/ }) as HTMLTextAreaElement;
const commit = () => fireEvent.click(screen.getByRole("button", { name: "Commit valid rows" }));
const reasons = () =>
  within(screen.getByRole("list", { name: "Rows that were not saved" }))
    .getAllByRole("listitem")
    .map((item) => item.textContent);

async function openAlpha(text: string, append: (args: any) => unknown): Promise<void> {
  setTauri({ ...engine(), data_append: append });
  render(<DataStudio live />);
  fireEvent.click(await screen.findByRole("button", { name: /Alpha/ }));
  fireEvent.change(await screen.findByRole("textbox", { name: /Author rows/ }), {
    target: { value: text },
  });
}

describe("committing authored rows", () => {
  it("clears the editor when every row was saved", async () => {
    await openAlpha(GOOD, () => ({ appended: 1, skipped_invalid: 0, skipped: [] }));
    commit();
    await waitFor(() => expect(editor().value).toBe(""));
  });

  it("keeps exactly the rejected rows, as typed, with their reasons", async () => {
    await openAlpha(`${TYPO}\n\n${GOOD}\n   \n${EMPTY}\n`, () => ({
      appended: 1,
      skipped_invalid: 2,
      skipped: [
        { row_number: 1, issues: ["Missing required field: output"] },
        { row_number: 3, issues: ["Required field is empty: instruction"] },
      ],
    }));
    commit();
    await waitFor(() => expect(editor().value).toBe(`${TYPO}\n${EMPTY}`));
    expect(reasons()).toEqual([
      "row 1: Missing required field: output",
      "row 2: Required field is empty: instruction",
    ]);
    expect(screen.getByRole("status").textContent).toContain("Committed 1 row.");
  });

  it("erases nothing when every row was rejected", async () => {
    await openAlpha(`${TYPO}\n${EMPTY}`, () => ({
      appended: 0,
      skipped_invalid: 2,
      skipped: [
        { row_number: 1, issues: ["first"] },
        { row_number: 2, issues: ["second"] },
      ],
    }));
    commit();
    expect((await screen.findByRole("alert")).textContent).toContain("No rows were committed.");
    expect(editor().value).toBe(`${TYPO}\n${EMPTY}`);
    expect(reasons()).toHaveLength(2);
  });

  it.each([
    ["an older engine sends no list", { appended: 1, skipped_invalid: 1 }],
    [
      "the counts do not match",
      { appended: 5, skipped_invalid: 1, skipped: [{ row_number: 1, issues: ["x"] }] },
    ],
    [
      "a row number is out of range",
      { appended: 1, skipped_invalid: 1, skipped: [{ row_number: 9, issues: ["x"] }] },
    ],
  ])("keeps all of the text and warns when %s", async (_case, result) => {
    await openAlpha(`${GOOD}\n${TYPO}`, () => result);
    commit();
    expect((await screen.findByRole("status")).textContent).toMatch(/added twice/);
    expect(editor().value).toBe(`${GOOD}\n${TYPO}`);
  });

  it("keeps the text when the engine refuses the commit", async () => {
    await openAlpha("{ nope", () => {
      throw "line 1: Invalid JSON";
    });
    commit();
    expect((await screen.findByRole("alert")).textContent).toContain("Invalid JSON");
    expect(editor().value).toBe("{ nope");
  });

  it("does not take typing while a commit is running", async () => {
    const pending = deferred<object>();
    await openAlpha(GOOD, () => pending.promise);
    commit();
    await waitFor(() => expect(editor().readOnly).toBe(true));
    pending.resolve({ appended: 1, skipped_invalid: 0, skipped: [] });
    await waitFor(() => expect(editor().readOnly).toBe(false));
    expect(calls.filter((call) => call.command === "data_append")).toHaveLength(1);
  });
});
