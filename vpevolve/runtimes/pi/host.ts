/** Thin Pi SDK host. Domain decisions and tools belong to Python modules. */
import { pathToFileURL } from "node:url";
import { createInterface } from "node:readline";
import { mkdirSync } from "node:fs";
import { join } from "node:path";

const send = (value: unknown) => process.stdout.write(JSON.stringify(value) + "\n");
const pending = new Map<number, {resolve: Function; reject: Function}>();
let sequence = 0;
function request(kind: string, data: unknown): Promise<any> {
  const id = ++sequence;
  return new Promise((resolve, reject) => { pending.set(id, {resolve, reject}); send({kind, id, data}); });
}
const lines = createInterface({input: process.stdin, terminal: false});
let started = false;
lines.on("line", (line) => {
  const message = JSON.parse(line);
  if (!started) {
    started = true;
    run(message).then(() => { lines.close(); process.exit(0); }).catch((error) => {
      send({kind: "fatal", error: String(error)}); process.exit(1);
    });
  } else {
    const p = pending.get(message.id);
    if (!p) return;
    pending.delete(message.id);
    Object.hasOwn(message, "error") ? p.reject(new Error(message.error || "Tool execution failed")) : p.resolve(message.result);
  }
});

function modelMessages(messages: any[], runDirectory: string) {
  const ids = new Map<string, string>();
  const stableId = (id: string) => {
    if (!ids.has(id)) ids.set(id, "call_" + (ids.size + 1));
    return ids.get(id);
  };
  const visible = messages.map(message => {
    const copy = {...message};
    const display = (text: string) => text.replaceAll(runDirectory + "/", "/run/");
    if (Array.isArray(copy.content)) {
      copy.content = copy.content.map((part: any) =>
        typeof part.text === "string" ? {...part, text: display(part.text)} : part);
    }
    if (typeof copy.content === "string") {
      copy.content = display(copy.content);
      if (copy.role === "tool" && copy.content.startsWith('Validation failed for tool "inspect_state"')) {
        copy.content = 'inspect_state takes no arguments. Use exactly {}. If already supplied, continue with the existing observation.';
      }
      if (copy.role === "tool" && copy.content.startsWith('Validation failed for tool "compile_candidate"')) {
        copy.content += '\nPass exactly one object named proposal. Its operations, local_actions and decision are nested inside proposal. For a local-only edit set proposal.operations to [].';
      }
    }
    if (copy.tool_calls) {
      copy.tool_calls = copy.tool_calls.map((call: any) => ({...call, id: stableId(call.id)}));
    }
    if (copy.tool_call_id) copy.tool_call_id = stableId(copy.tool_call_id);
    return copy;
  });
  return {visible, ids: Object.fromEntries(ids)};
}

async function run(config: any) {
  const sdk = await import(pathToFileURL(join(config.piRuntime,
    "node_modules/@earendil-works/pi-coding-agent/dist/index.js")).href);
  const {createAgentSession, ModelRuntime, SessionManager, SettingsManager, DefaultResourceLoader} = sdk;
  const {createAssistantMessageEventStream} = await import(pathToFileURL(join(config.piRuntime,
    "node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/utils/event-stream.js")).href);
  const agentDir = join(config.directory, "pi-config");
  mkdirSync(agentDir, {recursive: true});
  const runtime = await ModelRuntime.create({authPath: join(agentDir, "auth.json"), modelsPath: null,
    allowModelNetwork: false, refreshOnCreate: false});
  const m = config.model;
  const key = m.api_key_env ? process.env[m.api_key_env] : "local-no-key";
  if (!key) throw new Error("Missing credential environment variable: " + m.api_key_env);
  runtime.registerProvider("vpevolve", {baseUrl: m.base_url, api: "openai-completions", apiKey: key,
    models: [{id: m.model, name: m.model, reasoning: false, input: ["text"],
      contextWindow: m.context_window, maxTokens: m.max_tokens,
      cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0},
      compat: {supportsDeveloperRole: false, supportsStore: false, maxTokensField: "max_tokens", ...m.compat}}]});
  const model = runtime.getModel("vpevolve", m.model);
  if (!model) throw new Error("Model registration failed");
  const stream = runtime.streamSimple.bind(runtime);
  let sessionCalls = 0;
  let finalToolSucceeded = false;
  let closingNow = false;
  let compacting = false;
  let eventWrites = Promise.resolve();
  runtime.streamSimple = async (model: any, context: any, options: any) => {
    const closing = config.finalPrompt && (closingNow || sessionCalls + 1 === m.max_session_calls);
    if ((m.max_session_calls && sessionCalls >= m.max_session_calls) || (closing && compacting)) {
      throw new Error("session_call_limit_reached:" + m.max_session_calls);
    }
    const call = await request("model_start", {model: m.model, messages: context.messages,
      system: context.systemPrompt, purpose: compacting ? "compaction" : closing ? "summary" : "agent"});
    sessionCalls += 1;
    const source = await stream(model, context, {...options, maxRetries: 0, maxTokens: m.max_tokens,
      temperature: m.temperature ?? 0, timeoutMs: m.timeout_ms ?? 180000,
      onPayload: async (payload: any) => {
        const final = options?.onPayload ? (await options.onPayload(payload, model) ?? payload) : payload;
        if (m.supports_seed && Number.isInteger(m.seed)) final.seed = m.seed;
        if (m.chat_template_kwargs) final.chat_template_kwargs = m.chat_template_kwargs;
        if (m.extra_body) Object.assign(final, m.extra_body);
        const {visible, ids} = modelMessages(final.messages, config.runDirectory);
        final.messages = visible;
        if (closing) {
          final.messages = [...final.messages, {role: "user", content: config.finalPrompt}];
          if (config.finalTool) {
            final.tools = final.tools.filter((tool: any) => tool.function.name === config.finalTool);
            if (final.tools.length !== 1) throw new Error("Missing final tool: " + config.finalTool);
            final.tool_choice = {type: "function", function: {name: config.finalTool}};
          } else {
            final.tool_choice = "none";
          }
        }
        if (!compacting && m.strict_tools?.length && final.tools) {
          for (const tool of final.tools) {
            if (tool.type === "function" && m.strict_tools.includes(tool.function.name)) {
              tool.function.strict = true;
            }
          }
        }
        if (m.tokenize_endpoint) final.max_tokens = m.max_tokens;
        await request("model_payload", {call, payload: final, toolIds: ids});
        return final;
      }});
    const recorded = createAssistantMessageEventStream();
    void (async () => {
      try {
        for await (const event of source) {
          if (event.type === "done" || event.type === "error") {
            await request("model_end", {call, message: event.message ?? event.error});
          }
          recorded.push(event);
        }
        recorded.end();
      } catch (error) {
        const message = {role: "assistant", content: [], api: model.api, provider: model.provider,
          model: model.id, timestamp: Date.now(), stopReason: "error", errorMessage: String(error),
          usage: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
            cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0}}};
        recorded.push({type: "error", reason: "error", error: message});
        recorded.end();
      }
    })();
    return recorded;
  };
  const settings = SettingsManager.inMemory({compaction: m.compaction ?? {enabled: false}, retry: {enabled: false},
    providerRetry: {maxRetries: 0}, quietStartup: true});
  const loader = new DefaultResourceLoader({cwd: config.directory, agentDir, settingsManager: settings,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true,
    agentsFilesOverride: () => ({agentsFiles: []}), systemPromptOverride: () => config.system});
  await loader.reload();
  const tools = config.tools.map((tool: any) => ({...tool, label: tool.name,
    execute: async (_id: string, params: unknown) => {
      if (config.finalPrompt && (closingNow || sessionCalls >= m.max_session_calls) && tool.name !== config.finalTool) {
        throw new Error("session_call_limit_reached:" + m.max_session_calls);
      }
      try {
        const value = await request("tool", {name: tool.name, arguments: params});
        if (tool.name === config.finalTool) finalToolSucceeded = true;
        return {content: [{type: "text", text: JSON.stringify(value)}], details: {},
          terminate: config.stopAfterTools.includes(tool.name)};
      } catch (error) {
        return {content: [{type: "text", text: JSON.stringify({error: String(error)})}], details: {}, isError: true};
      }
    }}));
  const {session} = await createAgentSession({cwd: config.directory, agentDir, modelRuntime: runtime, model,
    thinkingLevel: "off", settingsManager: settings, resourceLoader: loader, noTools: "builtin",
    tools: tools.map((t: any) => t.name), customTools: tools,
    sessionManager: SessionManager.create(config.directory, join(config.directory, "sessions"))});
  session.subscribe((event: any) => {
    if (event.type === "compaction_start" || event.type === "compaction_end") {
      compacting = event.type === "compaction_start";
      eventWrites = eventWrites.then(() => request("compaction_event", event));
    }
  });
  await session.prompt(config.prompt);
  if (config.finalTool && !finalToolSucceeded && sessionCalls < m.max_session_calls) {
    const last = [...session.messages].reverse().find((message: any) => message.role === "assistant");
    if (last?.stopReason === "stop" || last?.stopReason === "length") {
      closingNow = true;
      await session.prompt("A textual response has not updated experience. Submit the revision now.");
    }
  }
  await eventWrites;
  const messages = session.messages;
  const last = [...messages].reverse().find((x: any) => x.role === "assistant");
  const text = last?.content?.filter((x: any) => x.type === "text").map((x: any) => x.text).join("\n") ?? "";
  send({kind: "done", text, sessionFile: session.sessionFile,
    stopReason: last?.stopReason, error: last?.errorMessage});
  session.dispose();
}
