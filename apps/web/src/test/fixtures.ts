import sample from "../platform/sample.json";
import backends from "../platform/backends.sample.json";
import type { Handler } from "./tauri";

export const SAMPLE = sample;

export const PROJECTS = {
  projects_root: "/p",
  count: 2,
  projects: [
    { id: "alpha", name: "Alpha", schema_id: "instruction", created_at: "", updated_at: "" },
    { id: "beta", name: "Beta", schema_id: "chat", created_at: "", updated_at: "" },
  ],
};

export const debt = (extra: object = {}) => ({
  example_count: 3,
  has_data: true,
  grade: "A",
  grade_reason: "",
  items: [],
  not_assessed: [],
  ...extra,
});

/** Handlers for an engine that is installed, with two projects and a host that can plan. */
export const engine = (): Record<string, Handler> => ({
  platform_probe: () => ({
    environment_profile: sample.profile,
    capability_report: sample.capabilities,
  }),
  platform_backends: () => backends,
  platform_plan: ({ sequenceLen }) => {
    const plan = structuredClone(sample.plan);
    plan.plan_hash = `plan-hash-for-sequence-length-${sequenceLen}`;
    plan.sequence.max_sequence_len = sequenceLen;
    return { run_plan: plan, fit_classification: sample.fit };
  },
  data_schemas: () => [
    {
      id: "instruction",
      name: "Instruction",
      version: "1",
      description: "",
      fields: [
        { name: "instruction", type: "text", required: true },
        { name: "output", type: "markdown", required: true },
      ],
      example: { instruction: "Say hello", output: "Hello" },
    },
    {
      id: "chat",
      name: "Chat",
      version: "1",
      description: "",
      fields: [{ name: "messages", type: "messages", required: true }],
      example: { messages: [{ role: "user", content: "Hi" }] },
    },
  ],
  data_projects: () => PROJECTS,
  data_debt: () => debt(),
});
