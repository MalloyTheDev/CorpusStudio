import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { engine } from "./test/fixtures";
import { setTauri } from "./test/tauri";

describe("App", () => {
  it("shows the sample run in a plain browser and keeps the live view off", async () => {
    render(<App />);
    expect(await screen.findByText("Resolved run plan")).toBeTruthy();
    expect((screen.getByRole("tab", { name: "Live host" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("says Data Studio needs the desktop app in a plain browser", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: "Data Studio" }));
    expect(await screen.findByText(/runs inside the Corpus Studio app/)).toBeTruthy();
  });

  it("probes this computer and shows the resolved plan in the desktop app", async () => {
    setTauri(engine());
    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: "Live host" }));
    fireEvent.click(await screen.findByRole("button", { name: "Probe & plan" }));
    expect(await screen.findByText("Resolved run plan")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Launch run" })).toBeTruthy();
  });
});

describe("ErrorBoundary", () => {
  it("shows the message instead of a blank window", () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const Broken = () => {
      throw new Error("engine sent nonsense");
    };
    render(
      <ErrorBoundary>
        <Broken />
      </ErrorBoundary>,
    );
    expect(screen.getByRole("alert").textContent).toContain("engine sent nonsense");
  });
});
