import * as vscode from 'vscode';

export interface OllamaStatus {
    connected: boolean;
    base_url: string;
    version?: string;
    active_model: string;
    active_model_installed: boolean;
    error?: string;
}

export interface ProviderStatusInfo {
    provider: string;
    display_name: string;
    configured: boolean;
    connected: boolean;
    info?: string;
    error?: string;
    is_active?: boolean;
}

export interface UsageStats {
    input_tokens: number;
    output_tokens: number;
    reasoning_tokens?: number;
    cache_hit_tokens?: number;
    cache_hit_rate?: number;
    total_tokens: number;
    cost_usd: number;
    context_window?: number;
}

export interface ContextWarningPayload {
    level: 'warning' | 'critical';
    input_tokens: number;
    context_window: number;
    usage_pct: number;
    model: string;
    source: string;
    message: string;
}

export const MODEL_CONTEXT_WINDOWS: Record<string, number> = {
    'deepseek-chat': 1000000,
    'deepseek-reasoner': 1000000,
    'gemini-2.5-flash': 1048576,
    'gemini-2.5-pro': 1048576,
    'gemini-2.0-flash': 1048576,
    'gpt-4.1': 1047576,
    'gpt-4.1-mini': 1047576,
    'o4-mini': 200000,
    'claude-sonnet-4-20250514': 200000,
    'claude-3-7-sonnet-latest': 200000,
    'claude-3-5-haiku-latest': 200000,
    'deepseek/deepseek-chat-v3-0324': 128000,
    'anthropic/claude-sonnet-4': 200000,
    'google/gemini-2.5-flash': 1048576,
    'openai/gpt-4.1-mini': 1047576,
};

export function getModelContextWindow(provider?: string, model?: string, fallback = 1000000): number {
    const rawModel = (model || '').trim();
    const prov = (provider || '').trim().toLowerCase();
    const cleanModel = rawModel.includes(':') && prov !== 'ollama'
        ? rawModel.slice(rawModel.indexOf(':') + 1).trim()
        : rawModel;
    if (cleanModel && MODEL_CONTEXT_WINDOWS[cleanModel] !== undefined) {
        return MODEL_CONTEXT_WINDOWS[cleanModel];
    }
    if (rawModel && MODEL_CONTEXT_WINDOWS[rawModel] !== undefined) {
        return MODEL_CONTEXT_WINDOWS[rawModel];
    }
    if (prov === 'ollama' || (!prov && rawModel.includes(':'))) {
        return fallback;
    }
    if (prov === 'deepseek' || cleanModel.toLowerCase().startsWith('deepseek-')) {
        return 1000000;
    }
    if (prov === 'gemini' || cleanModel.toLowerCase().startsWith('gemini-')) {
        return 1048576;
    }
    return fallback;
}

export function computeContextWarning(
    inputTokens: number,
    contextWindow: number,
    model = '',
    source = 'chat'
): ContextWarningPayload | null {
    if (!Number.isFinite(contextWindow) || contextWindow <= 0 || !Number.isFinite(inputTokens) || inputTokens <= 0) {
        return null;
    }
    const ratio = inputTokens / contextWindow;
    if (ratio < 0.75) {
        return null;
    }
    const level: 'warning' | 'critical' = ratio >= 0.9 ? 'critical' : 'warning';
    const usagePct = Math.round(ratio * 1000) / 10;
    const modelLabel = model ? ` (${model})` : '';
    const message = level === 'critical'
        ? `Context window${modelLabel} is ${usagePct}% full (${inputTokens.toLocaleString()} / ${contextWindow.toLocaleString()} tokens). Start a new conversation now to avoid truncation or tool loops.`
        : `Context window${modelLabel} is ${usagePct}% full (${inputTokens.toLocaleString()} / ${contextWindow.toLocaleString()} tokens). Start a new conversation soon to avoid truncation or loops.`;
    return {
        level,
        input_tokens: inputTokens,
        context_window: contextWindow,
        usage_pct: usagePct,
        model,
        source,
        message,
    };
}

export interface HealthResponse {
    status: string;
    app_name: string;
    version: string;
    timestamp: string;
    python_version: string;
    workspace_root?: string;
    active_provider?: string;
    active_model?: string;
    providers?: Record<string, ProviderStatusInfo>;
    usage?: UsageStats;
    ollama: OllamaStatus;
    memory?: {
        pid: number;
        process_rss_mb?: number;
        host_total_ram_gb?: number;
        host_available_ram_gb?: number;
    };
}

export interface ModelInfo {
    name: string;
    provider?: string;
    display_name?: string;
    size_bytes?: number;
    modified_at?: string;
    format?: string;
    family?: string;
    parameter_size?: string;
    quantization_level?: string;
    supports_tools?: boolean;
    supports_thinking?: boolean;
    configured?: boolean;
    is_active: boolean;
}

export interface ModelListResponse {
    connected: boolean;
    active_provider?: string;
    active_model: string;
    models: ModelInfo[];
    providers?: Record<string, ProviderStatusInfo>;
    total_count: number;
    error?: string;
}

export interface ProjectSummary {
    workspace_root: string;
    languages: Record<string, number>;
    primary_language?: string;
    frameworks: string[];
    entry_points: string[];
    config_files: string[];
    test_directories: string[];
    total_files_scanned: number;
    structure_tree: string;
}

export interface ApprovalRequest {
    id: string;
    operation: string;
    file_path?: string;
    relative_path?: string;
    command?: string;
    diff?: string;
    original_content?: string;
    proposed_content?: string;
    additions: number;
    deletions: number;
    status: string;
    description: string;
    created_at: string;
}

export interface FileOperationResult {
    success: boolean;
    operation: string;
    file_path: string;
    relative_path: string;
    message: string;
    approval_required: boolean;
    approval_request?: ApprovalRequest;
    diff?: string;
}

export interface SwarmMemberInfo {
    swarm_id: string;
    name: string;
    role: string;
    model: string;
    provider: string;
    status: string;
    workspace_mode: string;
    branch_name?: string;
    usage?: UsageStats;
    error?: string;
}

export interface SwarmBoardMessage {
    id: string;
    swarm_id: string;
    seq: number;
    sender: string;
    mentions: string[];
    refs: number[];
    reply_to_seq?: number;
    content: string;
    is_done: boolean;
    created_at: string;
}

export interface SwarmLogEntry {
    id: number;
    swarm_id: string;
    member_name: string;
    event_type: string;
    payload: Record<string, any>;
    created_at: string;
}

export type SwarmLogExportMode = 'single' | 'split';
export type SwarmLogExportFormat = 'json' | 'markdown';
export type SwarmLogFilterMode = 'raw' | 'important';

export interface SwarmLogExportOptions {
    mode?: SwarmLogExportMode;
    format?: SwarmLogExportFormat;
    member?: string;
    filter?: SwarmLogFilterMode;
}

export interface SwarmLogExportResult {
    data: Uint8Array;
    filename: string;
    contentType: string;
}

export class BackendService {
    private backendUrl: string;

    constructor() {
        const config = vscode.workspace.getConfiguration('localforge');
        this.backendUrl = config.get<string>('backendUrl', 'http://127.0.0.1:8765').replace(/\/+$/, '');
    }

    public updateBackendUrl(url: string) {
        this.backendUrl = url.replace(/\/+$/, '');
    }

    public async checkHealth(): Promise<{ ok: boolean; data?: HealthResponse; error?: string }> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 4000);

            const res = await fetch(`${this.backendUrl}/health`, {
                signal: controller.signal
            });
            clearTimeout(timeout);

            if (!res.ok) {
                return { ok: false, error: `Backend responded with HTTP ${res.status}` };
            }

            const data = (await res.json()) as HealthResponse;
            return { ok: true, data };
        } catch (err: any) {
            const msg = err.name === 'AbortError' ? 'Connection timed out' : err.message || 'Cannot reach backend';
            return { ok: false, error: msg };
        }
    }

    public async listModels(): Promise<ModelListResponse> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 5000);

            const res = await fetch(`${this.backendUrl}/api/models`, {
                signal: controller.signal
            });
            clearTimeout(timeout);

            if (!res.ok) {
                return {
                    connected: false,
                    active_model: '',
                    models: [],
                    total_count: 0,
                    error: `HTTP ${res.status}`
                };
            }

            return (await res.json()) as ModelListResponse;
        } catch (err: any) {
            return {
                connected: false,
                active_model: '',
                models: [],
                total_count: 0,
                error: err.message || 'Cannot reach backend'
            };
        }
    }

    public async getModelCatalog(): Promise<{
        active_provider: string;
        active_model: string;
        coordinator_model?: string;
        worker_model?: string;
        verifier_model?: string;
        providers: Record<string, ProviderStatusInfo>;
        models: ModelInfo[];
    } | null> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 5000);
            const res = await fetch(`${this.backendUrl}/api/models/catalog`, { signal: controller.signal });
            clearTimeout(timeout);
            if (!res.ok) return null;
            return (await res.json()) as any;
        } catch {
            return null;
        }
    }

    public async setActiveModel(modelName: string, provider?: string): Promise<{ success: boolean; message: string }> {
        try {
            const res = await fetch(`${this.backendUrl}/api/models/active`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_name: modelName, provider })
            });

            if (!res.ok) {
                return { success: false, message: `Failed to set model: HTTP ${res.status}` };
            }

            const data: any = await res.json();
            const label = data.active_provider ? `${data.active_provider}:${data.active_model}` : data.active_model;
            return {
                success: true,
                message: data.warning ? `${label} activated. (Warning: ${data.warning})` : `Active model set to ${label}`
            };
        } catch (err: any) {
            return { success: false, message: err.message || 'Failed to communicate with backend' };
        }
    }

    public async getRuntimeSettings(): Promise<Record<string, any> | null> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 4000);
            const res = await fetch(`${this.backendUrl}/api/settings`, { signal: controller.signal });
            clearTimeout(timeout);
            if (!res.ok) return null;
            return (await res.json()) as Record<string, any>;
        } catch {
            return null;
        }
    }

    public async streamChat(
        sessionId: string,
        message: string,
        callbacks: {
            onStart?: (model: string) => void;
            onToken: (token: string) => void;
            onUsage?: (usage: UsageStats) => void;
            onContextWarning?: (warning: ContextWarningPayload) => void;
            onDone: (fullText: string) => void;
            onError: (error: string) => void;
        },
        signal?: AbortSignal
    ): Promise<void> {
        try {
            const res = await fetch(`${this.backendUrl}/api/chat`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'text/event-stream'
                },
                body: JSON.stringify({
                    session_id: sessionId,
                    message: message
                }),
                signal: signal
            });

            if (!res.ok) {
                callbacks.onError(`Backend returned HTTP ${res.status}: ${res.statusText}`);
                return;
            }

            if (!res.body) {
                callbacks.onError('Response body is null');
                return;
            }

            const reader = res.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) {
                    break;
                }

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n\n');
                buffer = lines.pop() || '';

                for (const block of lines) {
                    if (!block.trim()) {
                        continue;
                    }

                    let eventType = 'message';
                    let dataStr = '';

                    const sublines = block.split('\n');
                    for (const subline of sublines) {
                        if (subline.startsWith('event: ')) {
                            eventType = subline.slice(7).trim();
                        } else if (subline.startsWith('data: ')) {
                            dataStr = subline.slice(6).trim();
                        }
                    }

                    if (eventType === 'start' && dataStr) {
                        try {
                            const parsed = JSON.parse(dataStr);
                            if (callbacks.onStart) {
                                callbacks.onStart(parsed.model || '');
                            }
                        } catch {}
                    } else if (eventType === 'token' && dataStr) {
                        try {
                            const parsed = JSON.parse(dataStr);
                            callbacks.onToken(parsed.token || '');
                        } catch {}
                    } else if (eventType === 'usage' && dataStr) {
                        try {
                            const parsed = JSON.parse(dataStr);
                            if (callbacks.onUsage) {
                                callbacks.onUsage(parsed as UsageStats);
                            }
                        } catch {}
                    } else if (eventType === 'context_warning' && dataStr) {
                        try {
                            const parsed = JSON.parse(dataStr);
                            if (callbacks.onContextWarning) {
                                callbacks.onContextWarning(parsed as ContextWarningPayload);
                            }
                        } catch {}
                    } else if (eventType === 'done' && dataStr) {
                        try {
                            const parsed = JSON.parse(dataStr);
                            if (parsed.usage && callbacks.onUsage) {
                                callbacks.onUsage(parsed.usage as UsageStats);
                            }
                            callbacks.onDone(parsed.full_text || '');
                        } catch {}
                    } else if (eventType === 'error' && dataStr) {
                        try {
                            const parsed = JSON.parse(dataStr);
                            callbacks.onError(parsed.error || 'Unknown error');
                        } catch {
                            callbacks.onError(dataStr);
                        }
                    }
                }
            }
        } catch (err: any) {
            if (err.name === 'AbortError') {
                callbacks.onDone('');
            } else {
                callbacks.onError(err.message || 'Stream connection failed');
            }
        }
    }

    public async stopChat(sessionId: string): Promise<boolean> {
        try {
            const res = await fetch(`${this.backendUrl}/api/chat/stop`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: sessionId })
            });
            return res.ok;
        } catch {
            return false;
        }
    }

    public async clearChatHistory(sessionId: string): Promise<boolean> {
        try {
            const res = await fetch(`${this.backendUrl}/api/chat/history?session_id=${encodeURIComponent(sessionId)}`, {
                method: 'DELETE'
            });
            return res.ok;
        } catch {
            return false;
        }
    }

    public async getProjectSummary(): Promise<ProjectSummary | null> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 4000);
            const res = await fetch(`${this.backendUrl}/api/context/summary`, { signal: controller.signal });
            clearTimeout(timeout);
            if (res.ok) {
                return (await res.json()) as ProjectSummary;
            }
            return null;
        } catch {
            return null;
        }
    }

    public async setWorkspacePath(path: string): Promise<boolean> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 4000);
            const res = await fetch(`${this.backendUrl}/api/context/workspace?path=${encodeURIComponent(path)}`, {
                method: 'POST',
                signal: controller.signal
            });
            clearTimeout(timeout);
            return res.ok;
        } catch {
            return false;
        }
    }

    public async getPendingApprovals(): Promise<ApprovalRequest[]> {
        try {
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 4000);
            const res = await fetch(`${this.backendUrl}/api/approvals`, { signal: controller.signal });
            clearTimeout(timeout);
            if (res.ok) {
                return (await res.json()) as ApprovalRequest[];
            }
            return [];
        } catch {
            return [];
        }
    }

    public async resolveApproval(
        requestId: string,
        approved: boolean,
        rejectionReason?: string
    ): Promise<FileOperationResult | null> {
        try {
            const res = await fetch(`${this.backendUrl}/api/approvals/${encodeURIComponent(requestId)}/resolve`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    approved: approved,
                    rejection_reason: rejectionReason
                })
            });
            if (res.ok) {
                return (await res.json()) as FileOperationResult;
            }
            return null;
        } catch {
            return null;
        }
    }

    private async consumeSse(
        res: Response,
        onEvent: (eventType: string, data: any) => void
    ): Promise<void> {
        if (!res.body) {
            throw new Error('Response stream body is null');
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) {
                    break;
                }

                buffer += decoder.decode(value, { stream: true });
                const blocks = buffer.split('\n\n');
                buffer = blocks.pop() || '';

                for (const block of blocks) {
                    if (!block.trim()) {
                        continue;
                    }

                    let eventType = 'message';
                    let dataStr = '';

                    for (const subline of block.split('\n')) {
                        if (subline.startsWith('event: ')) {
                            eventType = subline.slice(7).trim();
                        } else if (subline.startsWith('data: ')) {
                            dataStr = subline.slice(6).trim();
                        }
                    }

                    if (dataStr) {
                        try {
                            onEvent(eventType, JSON.parse(dataStr));
                        } catch {
                            onEvent(eventType, { raw: dataStr });
                        }
                    }
                }
            }
        } finally {
            try {
                reader.releaseLock();
            } catch {}
        }
    }

    public async runAssistantStream(
        sessionId: string,
        message: string,
        callbacks: {
            onEvent: (eventType: string, data: any) => void;
            onError: (error: string) => void;
            onDone: () => void;
        },
        signal?: AbortSignal,
        model?: string
    ): Promise<void> {
        const config = vscode.workspace.getConfiguration('localforge');
        const maxIterations = config.get<number>('maxIterations', 16);
        const approvalMode = config.get<'manual' | 'auto' | 'turbo'>('approvalMode')
            || (config.get<boolean>('autoApprove', false) ? 'turbo' : 'auto');
        const autoApprove = approvalMode === 'turbo';

        try {
            const res = await fetch(`${this.backendUrl}/api/assistant`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'text/event-stream'
                },
                body: JSON.stringify({
                    session_id: sessionId,
                    message: message,
                    model: model,
                    max_iterations: maxIterations,
                    auto_approve: autoApprove,
                    approval_mode: approvalMode
                }),
                signal: signal
            });

            if (!res.ok) {
                let errDetail = `Backend returned HTTP ${res.status}`;
                try {
                    const errJson: any = await res.json();
                    if (errJson.detail) errDetail = errJson.detail;
                } catch {}
                callbacks.onError(errDetail);
                return;
            }

            await this.consumeSse(res, callbacks.onEvent);
            callbacks.onDone();
        } catch (err: any) {
            if (err.name === 'AbortError') {
                callbacks.onDone();
            } else {
                callbacks.onError(err.message || 'Assistant stream failed');
            }
        }
    }

    public async stopAssistant(sessionId: string): Promise<boolean> {
        try {
            const controller = new AbortController();
            const timer = setTimeout(() => controller.abort(), 3500);
            const res = await fetch(`${this.backendUrl}/api/assistant/stop`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: sessionId }),
                signal: controller.signal
            });
            clearTimeout(timer);
            return res.ok;
        } catch {
            return false;
        }
    }

    public async runAgentTaskStream(
        sessionId: string,
        prompt: string,
        callbacks: {
            onEvent: (eventType: string, data: any) => void;
            onError: (error: string) => void;
            onDone: () => void;
        },
        signal?: AbortSignal
    ): Promise<void> {
        const config = vscode.workspace.getConfiguration('localforge');
        const maxIterations = config.get<number>('maxIterations', 16);
        const maxRepairAttempts = config.get<number>('maxRepairAttempts', 4);
        const approvalMode = config.get<'manual' | 'auto' | 'turbo'>('approvalMode')
            || (config.get<boolean>('autoApprove', false) ? 'turbo' : 'auto');
        const autoApprove = approvalMode === 'turbo';

        try {
            const res = await fetch(`${this.backendUrl}/api/agent/run`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'text/event-stream'
                },
                body: JSON.stringify({
                    session_id: sessionId,
                    prompt: prompt,
                    max_iterations: maxIterations,
                    max_repair_attempts: maxRepairAttempts,
                    auto_approve: autoApprove,
                    approval_mode: approvalMode
                }),
                signal: signal
            });

            if (!res.ok) {
                let errDetail = `Backend returned HTTP ${res.status}`;
                try {
                    const errJson: any = await res.json();
                    if (errJson.detail) errDetail = errJson.detail;
                } catch {}
                callbacks.onError(errDetail);
                return;
            }

            await this.consumeSse(res, callbacks.onEvent);
            callbacks.onDone();
        } catch (err: any) {
            if (err.name === 'AbortError') {
                callbacks.onDone();
            } else {
                callbacks.onError(err.message || 'Agent stream failed');
            }
        }
    }

    public async stopAgentTask(sessionId: string): Promise<boolean> {
        try {
            const controller = new AbortController();
            const timer = setTimeout(() => controller.abort(), 3500);
            const res = await fetch(`${this.backendUrl}/api/agent/stop`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: sessionId }),
                signal: controller.signal
            });
            clearTimeout(timer);
            return res.ok;
        } catch {
            return false;
        }
    }

    public async listSwarms(limit = 10): Promise<Array<Record<string, any>>> {
        try {
            const res = await fetch(`${this.backendUrl}/api/swarm?limit=${limit}`);
            if (!res.ok) return [];
            const data: any = await res.json();
            return data.swarms || [];
        } catch {
            return [];
        }
    }

    public async getSwarmDetail(swarmId: string): Promise<{
        swarm: Record<string, any>;
        members: SwarmMemberInfo[];
        board: SwarmBoardMessage[];
    } | null> {
        try {
            const res = await fetch(`${this.backendUrl}/api/swarm/${encodeURIComponent(swarmId)}`);
            if (!res.ok) return null;
            return (await res.json()) as any;
        } catch {
            return null;
        }
    }

    public async postSwarmBoardMessage(swarmId: string, content: string, sender = 'user'): Promise<SwarmBoardMessage | null> {
        try {
            const res = await fetch(`${this.backendUrl}/api/swarm/${encodeURIComponent(swarmId)}/board`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ sender, content })
            });
            if (!res.ok) return null;
            const data: any = await res.json();
            return data.message || null;
        } catch {
            return null;
        }
    }

    public async getSwarmLogs(swarmId: string, member?: string): Promise<SwarmLogEntry[]> {
        try {
            const q = member ? `?member=${encodeURIComponent(member)}` : '';
            const res = await fetch(`${this.backendUrl}/api/swarm/${encodeURIComponent(swarmId)}/logs${q}`);
            if (!res.ok) return [];
            const data: any = await res.json();
            return data.logs || [];
        } catch {
            return [];
        }
    }

    private _parseContentDispositionFilename(headerValue: string | null): string | null {
        if (!headerValue) return null;
        const utf8Match = /filename\*=UTF-8''([^;\r\n]+)/i.exec(headerValue);
        if (utf8Match && utf8Match[1]) {
            try {
                const decoded = decodeURIComponent(utf8Match[1].trim().replace(/^["']|["']$/g, ''));
                const base = decoded.split(/[/\\]/).pop()?.trim();
                if (base && base !== '.' && base !== '..') return base;
            } catch {
                // fall through to standard filename parameter
            }
        }
        const match = /filename=(?:"([^"]+)"|([^;\r\n]+))/i.exec(headerValue);
        const raw = (match?.[1] || match?.[2] || '').trim();
        if (!raw) return null;
        const base = raw.split(/[/\\]/).pop()?.trim();
        return base && base !== '.' && base !== '..' ? base : null;
    }

    public async exportSwarmLogs(
        swarmId: string,
        options: SwarmLogExportOptions = {}
    ): Promise<SwarmLogExportResult> {
        const mode: SwarmLogExportMode = options.mode === 'split' ? 'split' : 'single';
        const format: SwarmLogExportFormat = options.format === 'markdown' ? 'markdown' : 'json';
        const member = options.member?.trim();
        const filter: SwarmLogFilterMode = options.filter === 'important' ? 'important' : 'raw';

        const params = new URLSearchParams({ mode, format });
        if (member) {
            params.set('member', member);
        }
        if (filter === 'important') {
            params.set('filter', 'important');
        }

        const url = `${this.backendUrl}/api/swarm/${encodeURIComponent(swarmId)}/logs/export?${params.toString()}`;
        const res = await fetch(url);
        if (!res.ok) {
            let detail = res.statusText || `HTTP ${res.status}`;
            try {
                const text = await res.text();
                if (text) {
                    try {
                        const parsed: any = JSON.parse(text);
                        detail = parsed?.detail || detail;
                    } catch {
                        detail = text;
                    }
                }
            } catch {
                // ignore body read errors
            }
            throw new Error(`Failed to export swarm logs (${res.status}): ${detail}`);
        }

        const buffer = await res.arrayBuffer();
        const data = new Uint8Array(buffer);
        const ext = mode === 'split' ? 'zip' : format === 'markdown' ? 'md' : 'json';
        const safeId = swarmId.replace(/[^a-zA-Z0-9._-]+/g, '_') || 'swarm';
        const logTag = filter === 'important' ? 'important_logs' : 'logs';
        const fallbackFilename = `swarm_${safeId}_${logTag}.${ext}`;
        const filename = this._parseContentDispositionFilename(res.headers.get('content-disposition')) || fallbackFilename;
        const defaultType = mode === 'split'
            ? 'application/zip'
            : format === 'markdown'
                ? 'text/markdown; charset=utf-8'
                : 'application/json';
        const contentType = res.headers.get('content-type') || defaultType;

        return { data, filename, contentType };
    }

    public async stopSwarm(swarmId: string): Promise<boolean> {
        try {
            const res = await fetch(`${this.backendUrl}/api/swarm/${encodeURIComponent(swarmId)}/stop`, {
                method: 'POST'
            });
            return res.ok;
        } catch {
            return false;
        }
    }

    public async clearAllMemory(): Promise<boolean> {
        try {
            const r1 = await fetch(`${this.backendUrl}/api/memory/conversations`, { method: 'DELETE' });
            const r2 = await fetch(`${this.backendUrl}/api/memory/project`, { method: 'DELETE' });
            await Promise.allSettled([
                fetch(`${this.backendUrl}/api/memory/tasks`, { method: 'DELETE' }),
                fetch(`${this.backendUrl}/api/memory/episodic`, { method: 'DELETE' }),
            ]);
            return r1.ok && r2.ok;
        } catch {
            return false;
        }
    }

    public async updateRuntimeSettings(settings: {
        active_provider?: string;
        default_model?: string;
        active_model?: string;
        coordinator_model?: string;
        worker_model?: string;
        verifier_model?: string;
        deepseek_api_key?: string;
        gemini_api_key?: string;
        openai_api_key?: string;
        anthropic_api_key?: string;
        openrouter_api_key?: string;
        ollama_base_url?: string;
        swarm_max_concurrent_workers?: number;
        swarm_default_workspace_mode?: string;
        approval_mode?: string;
        context_window?: number;
        max_reasoning_turns?: number;
        max_repair_attempts?: number;
        request_timeout_seconds?: number;
        max_observation_chars?: number;
        num_predict_chat?: number;
        enable_thinking?: boolean;
        keep_alive?: string;
        num_thread?: number;
    }): Promise<boolean> {
        try {
            const res = await fetch(`${this.backendUrl}/api/settings`, {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(settings)
            });
            return res.ok;
        } catch {
            return false;
        }
    }
}
