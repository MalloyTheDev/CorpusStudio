import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";
import { invoke, removeTauri } from "./tauri";

// Every engine call goes through this module; tests answer it with setTauri().
vi.mock("@tauri-apps/api/core", () => ({
  invoke,
  Channel: class {
    onmessage: (message: unknown) => void = () => {};
  },
}));

afterEach(() => {
  cleanup();
  removeTauri();
  localStorage.clear();
});
