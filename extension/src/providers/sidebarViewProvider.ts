import * as path from 'path';
import * as vscode from 'vscode';
import {
    ApprovalRequest,
    BackendService,
    ContextWarningPayload,
    ModelInfo,
    ProviderStatusInfo,
    SwarmLogExportFormat,
    SwarmLogExportMode,
    SwarmLogFilterMode,
    computeContextWarning,
    getModelContextWindow,
} from '../services/backendService';
import { DiffContentProvider } from './diffContentProvider';

const SECRET_KEYS: Record<string, string> = {
    deepseekApiKey: 'localforge.secret.deepseekApiKey',
    geminiApiKey: 'localforge.secret.geminiApiKey',
    openaiApiKey: 'localforge.secret.openaiApiKey',
    anthropicApiKey: 'localforge.secret.anthropicApiKey',
    openrouterApiKey: 'localforge.secret.openrouterApiKey',
};

export class SidebarViewProvider implements vscode.WebviewViewProvider {
    public static readonly viewType = 'localforge-ai-sidebar';
    private _view?: vscode.WebviewView;
    private _activeSessionId: string = 'default';
    private _activeSwarmId: string | null = null;
    private _currentAbortController: AbortController | null = null;
    private _pendingApprovals: ApprovalRequest[] = [];
    private _activeProvider: string = 'deepseek';
    private _activeModel: string = 'deepseek-chat';
    private _configuredContextWindow: number = 4096;

    constructor(
        private readonly _extensionUri: vscode.Uri,
        private readonly _backendService: BackendService,
        private readonly _diffProvider?: DiffContentProvider,
        private readonly _secrets?: vscode.SecretStorage
    ) {}

    public async syncSecretsToBackend(): Promise<void> {
        if (!this._secrets) {
            return;
        }
        const patch: Record<string, string> = {};
        const ds = await this._secrets.get(SECRET_KEYS.deepseekApiKey);
        const gm = await this._secrets.get(SECRET_KEYS.geminiApiKey);
        const oa = await this._secrets.get(SECRET_KEYS.openaiApiKey);
        const an = await this._secrets.get(SECRET_KEYS.anthropicApiKey);
        const or = await this._secrets.get(SECRET_KEYS.openrouterApiKey);
        if (ds) patch.deepseek_api_key = ds;
        if (gm) patch.gemini_api_key = gm;
        if (oa) patch.openai_api_key = oa;
        if (an) patch.anthropic_api_key = an;
        if (or) patch.openrouter_api_key = or;
        if (Object.keys(patch).length > 0) {
            await this._backendService.updateRuntimeSettings(patch);
        }
    }

    public resolveWebviewView(
        webviewView: vscode.WebviewView,
        _context: vscode.WebviewViewResolveContext,
        _token: vscode.CancellationToken
    ) {
        this._view = webviewView;

        webviewView.webview.options = {
            enableScripts: true,
            localResourceRoots: [this._extensionUri]
        };

        webviewView.webview.html = this._getHtmlForWebview(webviewView.webview);

        webviewView.webview.onDidReceiveMessage(async (data) => {
            switch (data.type) {
                case 'refreshStatus': {
                    await this.updateStatus();
                    break;
                }
                case 'selectModel': {
                    if (data.provider) this._activeProvider = data.provider;
                    if (data.model) this._activeModel = data.model;
                    const result = await this._backendService.setActiveModel(data.model, data.provider);
                    if (result.success) {
                        vscode.window.showInformationMessage(result.message);
                    } else {
                        vscode.window.showErrorMessage(result.message);
                    }
                    await this.updateStatus();
                    break;
                }
                case 'selectProvider': {
                    if (data.provider) this._activeProvider = data.provider;
                    await this._backendService.updateRuntimeSettings({ active_provider: data.provider });
                    await this.updateStatus();
                    break;
                }
                case 'setApprovalMode': {
                    const mode = (data.approvalMode === 'manual' || data.approvalMode === 'turbo') ? data.approvalMode : 'auto';
                    const config = vscode.workspace.getConfiguration('localforge');
                    const target = vscode.ConfigurationTarget.Global;
                    await config.update('approvalMode', mode, target);
                    await config.update('autoApprove', mode === 'turbo', target);
                    await this._backendService.updateRuntimeSettings({ approval_mode: mode });
                    await this._sendCurrentSettings();
                    break;
                }
                case 'sendMessage': {
                    await this._handleSendMessage(data.text, data.model);
                    break;
                }
                case 'stopGeneration': {
                    await this._handleStopGeneration();
                    break;
                }
                case 'stopSwarm': {
                    const sid = data.swarmId || this._activeSwarmId;
                    if (sid) {
                        await this._backendService.stopSwarm(sid);
                    }
                    await this._handleStopGeneration();
                    break;
                }
                case 'postBoardMessage': {
                    const sid = data.swarmId || this._activeSwarmId;
                    if (sid && data.content) {
                        await this._backendService.postSwarmBoardMessage(sid, data.content, 'user');
                        const detail = await this._backendService.getSwarmDetail(sid);
                        if (detail) {
                            this._view?.webview.postMessage({
                                type: 'swarmSnapshot',
                                swarm: detail.swarm,
                                members: detail.members,
                                board: detail.board,
                            });
                        }
                    }
                    break;
                }
                case 'loadWorkerLogs': {
                    const sid = data.swarmId || this._activeSwarmId;
                    if (sid) {
                        const logs = await this._backendService.getSwarmLogs(sid, data.member);
                        this._view?.webview.postMessage({
                            type: 'workerLogsLoaded',
                            swarmId: sid,
                            member: data.member,
                            logs,
                        });
                    }
                    break;
                }
                case 'refreshSwarm': {
                    const sid = data.swarmId || this._activeSwarmId;
                    if (sid) {
                        const detail = await this._backendService.getSwarmDetail(sid);
                        if (detail) {
                            this._view?.webview.postMessage({
                                type: 'swarmSnapshot',
                                swarm: detail.swarm,
                                members: detail.members,
                                board: detail.board,
                            });
                        }
                    }
                    break;
                }
                case 'exportSwarmLogs': {
                    await this._handleExportSwarmLogs(data);
                    break;
                }
                case 'newChat': {
                    await this._handleNewChat();
                    break;
                }
                case 'resolveApproval': {
                    await this._handleResolveApproval(data.requestId, data.approved);
                    break;
                }
                case 'openNativeDiff': {
                    await this._handleOpenNativeDiff(data.requestId);
                    break;
                }
                case 'clearMemory': {
                    const choice = await vscode.window.showWarningMessage(
                        'Clear all LocalForge-AI conversation and project memory?',
                        { modal: true },
                        'Clear Memory'
                    );
                    if (choice === 'Clear Memory') {
                        const ok = await this._backendService.clearAllMemory();
                        if (ok) {
                            this._view?.webview.postMessage({ type: 'clearMessages' });
                            vscode.window.showInformationMessage('LocalForge-AI: Memory cleared.');
                        } else {
                            vscode.window.showErrorMessage('LocalForge-AI: Failed to clear backend memory.');
                        }
                    }
                    break;
                }
                case 'saveSettings': {
                    await this._handleSaveSettings(data.settings);
                    break;
                }
                case 'loadSettings': {
                    await this._sendCurrentSettings();
                    break;
                }
                case 'resetSettings': {
                    await this._handleResetSettings();
                    break;
                }
                case 'clientError': {
                    vscode.window.showErrorMessage(`LocalForge UI Error: ${data.message}`);
                    break;
                }
            }
        });

        void this.syncSecretsToBackend().then(() => this.updateStatus());
        void this._sendCurrentSettings();
    }

    private async _handleResolveApproval(requestId: string, approved: boolean) {
        const result = await this._backendService.resolveApproval(requestId, approved);
        if (result) {
            if (result.success) {
                vscode.window.showInformationMessage(`LocalForge-AI: ${result.message}`);
            } else {
                vscode.window.showWarningMessage(`LocalForge-AI: ${result.message}`);
            }
        }
        await this.refreshApprovals();
    }

    private async _handleOpenNativeDiff(requestId: string) {
        if (!this._diffProvider) {
            return;
        }
        const approval = this._pendingApprovals.find((a) => a.id === requestId);
        if (!approval) {
            return;
        }

        const relPath = approval.relative_path || 'proposed_change';
        const leftUri = vscode.Uri.parse(`${DiffContentProvider.scheme}://original/${requestId}/${relPath}`);
        const rightUri = vscode.Uri.parse(`${DiffContentProvider.scheme}://proposed/${requestId}/${relPath}`);

        this._diffProvider.setContent(leftUri, approval.original_content || '');
        this._diffProvider.setContent(rightUri, approval.proposed_content || '');

        await vscode.commands.executeCommand(
            'vscode.diff',
            leftUri,
            rightUri,
            `LocalForge Review: ${relPath} (${approval.operation})`
        );
    }

    public async refreshApprovals() {
        if (!this._view) {
            return;
        }
        this._pendingApprovals = await this._backendService.getPendingApprovals();
        this._view.webview.postMessage({
            type: 'approvalsUpdate',
            approvals: this._pendingApprovals
        });
    }

    private _getActiveContextWindow(provider?: string, model?: string): number {
        const prov = (provider || this._activeProvider || '').trim().toLowerCase();
        const mod = (model || this._activeModel || '').trim();
        const fallback = prov === 'ollama' ? this._configuredContextWindow : 65536;
        return getModelContextWindow(prov, mod, fallback);
    }

    private _emitUsageAndFallbackWarning(
        usage: Record<string, any>,
        provider: string,
        model: string,
        sawContextWarning: boolean,
        sawMultiStep: boolean
    ): boolean {
        const ctxWindow = Number(usage.context_window || this._getActiveContextWindow(provider, model));
        const isSingleTurn = !sawMultiStep;
        this._view?.webview.postMessage({
            type: 'usageUpdate',
            usage,
            contextWindow: ctxWindow,
            model,
            isSingleTurn,
        });
        if (!sawContextWarning && (isSingleTurn || usage.context_window)) {
            const inputTokens = Number(usage.input_tokens || 0);
            const fallbackWarning: ContextWarningPayload | null = computeContextWarning(
                inputTokens,
                ctxWindow,
                model,
                isSingleTurn ? 'chat' : 'agent'
            );
            if (fallbackWarning) {
                this._view?.webview.postMessage({
                    type: 'contextWarning',
                    warning: fallbackWarning,
                });
                return true;
            }
        }
        return sawContextWarning;
    }

    private async _handleSendMessage(text: string, model?: string) {
        if (!text || !text.trim() || !this._view) {
            return;
        }

        const trimmed = text.trim();
        if (trimmed === '/new') {
            await this._handleNewChat();
            return;
        }
        if (trimmed === '/status') {
            await this.updateStatus();
            this._view.webview.postMessage({ type: 'streamDone', fullText: 'Status refreshed.' });
            return;
        }

        if (this._currentAbortController) {
            this._currentAbortController.abort();
            this._currentAbortController = null;
        }

        this._currentAbortController = new AbortController();

        this._view.webview.postMessage({
            type: 'streamStart',
            userText: text
        });

        let finalText = '';
        let settled = false;
        let turnProvider = this._activeProvider;
        let turnModel = model || this._activeModel;
        let sawContextWarning = false;
        let sawMultiStep = false;

        const finish = (fullText: string) => {
            if (settled) {
                return;
            }
            settled = true;
            this._view?.webview.postMessage({ type: 'streamDone', fullText });
            this._currentAbortController = null;
            void this.refreshApprovals();
            void this.updateStatus();
        };

        try {
            await this._backendService.runAssistantStream(
                this._activeSessionId,
                text,
                {
                    onEvent: async (eventType, data) => {
                        if (eventType === 'approval_required') {
                            await this.refreshApprovals();
                        }

                        if (eventType === 'swarm_init' && data.swarm_id) {
                            this._activeSwarmId = data.swarm_id;
                            sawMultiStep = true;
                        }

                        if (eventType === 'tool_call' || eventType === 'plan') {
                            sawMultiStep = true;
                        }

                        if (eventType === 'route') {
                            if (data.mode === 'agent' || data.mode === 'swarm') {
                                sawMultiStep = true;
                            }
                            if (data.provider) turnProvider = data.provider;
                            if (data.model) turnModel = data.model;
                            this._view?.webview.postMessage({
                                type: 'assistantRoute',
                                mode: data.mode,
                                source: data.source,
                                swarmId: data.swarm_id
                            });
                            return;
                        }

                        if (eventType === 'token') {
                            this._view?.webview.postMessage({ type: 'streamToken', token: data.token || '' });
                            return;
                        }

                        if (eventType === 'start') {
                            if (data.provider) {
                                turnProvider = data.provider;
                                this._activeProvider = data.provider;
                            }
                            if (data.model) {
                                turnModel = data.model;
                                this._activeModel = data.model;
                            }
                            this._view?.webview.postMessage({
                                type: 'streamModelInfo',
                                model: data.model,
                                provider: data.provider,
                                contextWindow: this._getActiveContextWindow(turnProvider, turnModel)
                            });
                            return;
                        }

                        if (eventType === 'context_warning') {
                            sawContextWarning = true;
                            this._view?.webview.postMessage({
                                type: 'contextWarning',
                                warning: data
                            });
                            return;
                        }

                        if (eventType === 'usage') {
                            sawContextWarning = this._emitUsageAndFallbackWarning(
                                data,
                                turnProvider,
                                turnModel,
                                sawContextWarning,
                                sawMultiStep
                            );
                            return;
                        }

                        if (eventType === 'done') {
                            if (data.full_text) {
                                finalText = data.full_text;
                            }
                            if (data.usage) {
                                sawContextWarning = this._emitUsageAndFallbackWarning(
                                    data.usage,
                                    turnProvider,
                                    turnModel,
                                    sawContextWarning,
                                    sawMultiStep
                                );
                            }
                            if (data.swarm_id && data.status) {
                                this._view?.webview.postMessage({
                                    type: 'agentEvent',
                                    eventType: 'swarm_status',
                                    data: { swarm_id: data.swarm_id, status: data.status }
                                });
                            }
                            return;
                        }

                        if (eventType === 'error') {
                            this._view?.webview.postMessage({ type: 'streamError', error: data.error || 'Unknown error' });
                            this._currentAbortController = null;
                            settled = true;
                            return;
                        }

                        this._view?.webview.postMessage({
                            type: 'agentEvent',
                            eventType: eventType,
                            data: data
                        });
                    },
                    onError: (error) => {
                        settled = true;
                        this._view?.webview.postMessage({ type: 'streamError', error });
                        this._currentAbortController = null;
                    },
                    onDone: () => finish(finalText)
                },
                this._currentAbortController.signal,
                model
            );
        } finally {
            if (!settled) {
                settled = true;
                this._currentAbortController = null;
                this._view?.webview.postMessage({ type: 'streamDone', fullText: finalText });
            }
        }
    }

    private async _handleStopGeneration() {
        if (this._currentAbortController) {
            this._currentAbortController.abort();
            this._currentAbortController = null;
        }
        this._view?.webview.postMessage({ type: 'streamStopped' });
        await this._backendService.stopAssistant(this._activeSessionId);
    }

    private async _handleNewChat() {
        if (this._currentAbortController) {
            this._currentAbortController.abort();
            this._currentAbortController = null;
        }
        this._activeSessionId = 'session_' + Date.now();
        this._activeSwarmId = null;
        await this._backendService.clearChatHistory(this._activeSessionId);
        this._view?.webview.postMessage({ type: 'clearMessages' });
        vscode.window.showInformationMessage('LocalForge-AI: New conversation initialized.');
    }

    private async _sendCurrentSettings() {
        const config = vscode.workspace.getConfiguration('localforge');
        const runtime = await this._backendService.getRuntimeSettings();
        const settings = {
            backendUrl: config.get<string>('backendUrl', 'http://127.0.0.1:8765'),
            activeProvider: runtime?.active_provider || config.get<string>('activeProvider', 'deepseek'),
            defaultModel: runtime?.active_model || config.get<string>('defaultModel', 'deepseek-chat'),
            coordinatorModel: runtime?.coordinator_model ?? config.get<string>('coordinatorModel', ''),
            workerModel: runtime?.worker_model ?? config.get<string>('workerModel', ''),
            verifierModel: runtime?.verifier_model ?? config.get<string>('verifierModel', ''),
            swarmMaxConcurrentWorkers: runtime?.swarm_max_concurrent_workers ?? config.get<number>('swarmMaxConcurrentWorkers', 4),
            swarmDefaultWorkspaceMode: runtime?.swarm_default_workspace_mode ?? config.get<string>('swarmDefaultWorkspaceMode', 'branch'),
            ollamaUrl: config.get<string>('ollamaUrl', 'http://127.0.0.1:11434'),
            contextWindow: config.get<number>('contextWindow', 4096),
            maxIterations: config.get<number>('maxIterations', 16),
            maxRepairAttempts: config.get<number>('maxRepairAttempts', 4),
            approvalMode: config.get<string>('approvalMode')
                || (config.get<boolean>('autoApprove', false) ? 'turbo' : 'auto'),
            autoApprove: config.get<boolean>('autoApprove', false),
            requestTimeout: config.get<number>('requestTimeout', 300),
            maxObservationChars: config.get<number>('maxObservationChars', 3600),
            streamingEnabled: config.get<boolean>('streamingEnabled', true),
            numPredict: config.get<number>('numPredict', 1024),
            disableThinking: config.get<boolean>('disableThinking', true),
            keepAlive: config.get<string>('keepAlive', '30m'),
            numThread: config.get<number>('numThread', 0),
            keyStatus: {
                deepseek: Boolean(runtime?.deepseek_api_key_set),
                gemini: Boolean(runtime?.gemini_api_key_set),
                openai: Boolean(runtime?.openai_api_key_set),
                anthropic: Boolean(runtime?.anthropic_api_key_set),
                openrouter: Boolean(runtime?.openrouter_api_key_set),
            }
        };
        this._activeProvider = settings.activeProvider;
        this._activeModel = settings.defaultModel;
        this._configuredContextWindow = settings.contextWindow;
        this._view?.webview.postMessage({ type: 'settingsLoaded', settings });
    }

    private async _handleSaveSettings(settings: Record<string, any>) {
        const config = vscode.workspace.getConfiguration('localforge');
        const target = vscode.ConfigurationTarget.Global;

        try {
            if (settings.backendUrl !== undefined) {
                await config.update('backendUrl', settings.backendUrl, target);
                this._backendService.updateBackendUrl(settings.backendUrl);
            }
            if (settings.activeProvider !== undefined) await config.update('activeProvider', settings.activeProvider, target);
            if (settings.defaultModel !== undefined) await config.update('defaultModel', settings.defaultModel, target);
            if (settings.coordinatorModel !== undefined) await config.update('coordinatorModel', settings.coordinatorModel, target);
            if (settings.workerModel !== undefined) await config.update('workerModel', settings.workerModel, target);
            if (settings.verifierModel !== undefined) await config.update('verifierModel', settings.verifierModel, target);
            if (settings.swarmMaxConcurrentWorkers !== undefined) await config.update('swarmMaxConcurrentWorkers', Number(settings.swarmMaxConcurrentWorkers), target);
            if (settings.swarmDefaultWorkspaceMode !== undefined) await config.update('swarmDefaultWorkspaceMode', settings.swarmDefaultWorkspaceMode, target);
            if (settings.ollamaUrl !== undefined) await config.update('ollamaUrl', settings.ollamaUrl, target);
            if (settings.contextWindow !== undefined) await config.update('contextWindow', Number(settings.contextWindow), target);
            if (settings.maxIterations !== undefined) await config.update('maxIterations', Number(settings.maxIterations), target);
            if (settings.maxRepairAttempts !== undefined) await config.update('maxRepairAttempts', Number(settings.maxRepairAttempts), target);
            if (settings.approvalMode !== undefined) {
                const mode = (settings.approvalMode === 'manual' || settings.approvalMode === 'turbo') ? settings.approvalMode : 'auto';
                await config.update('approvalMode', mode, target);
                await config.update('autoApprove', mode === 'turbo', target);
            } else if (settings.autoApprove !== undefined) {
                await config.update('autoApprove', Boolean(settings.autoApprove), target);
            }
            if (settings.requestTimeout !== undefined) await config.update('requestTimeout', Number(settings.requestTimeout), target);
            if (settings.maxObservationChars !== undefined) await config.update('maxObservationChars', Number(settings.maxObservationChars), target);
            if (settings.streamingEnabled !== undefined) await config.update('streamingEnabled', Boolean(settings.streamingEnabled), target);
            if (settings.numPredict !== undefined) await config.update('numPredict', Number(settings.numPredict), target);
            if (settings.disableThinking !== undefined) await config.update('disableThinking', Boolean(settings.disableThinking), target);
            if (settings.keepAlive !== undefined) await config.update('keepAlive', String(settings.keepAlive), target);
            if (settings.numThread !== undefined) await config.update('numThread', Number(settings.numThread), target);

            if (this._secrets) {
                for (const [field, storageKey] of Object.entries(SECRET_KEYS)) {
                    const val = settings[field];
                    if (typeof val === 'string' && val.trim()) {
                        await this._secrets.store(storageKey, val.trim());
                    }
                }
            }

            await this._backendService.updateRuntimeSettings({
                active_provider: settings.activeProvider,
                default_model: settings.defaultModel,
                active_model: settings.defaultModel,
                coordinator_model: settings.coordinatorModel,
                worker_model: settings.workerModel,
                verifier_model: settings.verifierModel,
                deepseek_api_key: settings.deepseekApiKey || undefined,
                gemini_api_key: settings.geminiApiKey || undefined,
                openai_api_key: settings.openaiApiKey || undefined,
                anthropic_api_key: settings.anthropicApiKey || undefined,
                openrouter_api_key: settings.openrouterApiKey || undefined,
                ollama_base_url: settings.ollamaUrl || undefined,
                swarm_max_concurrent_workers: settings.swarmMaxConcurrentWorkers ? Number(settings.swarmMaxConcurrentWorkers) : undefined,
                swarm_default_workspace_mode: settings.swarmDefaultWorkspaceMode,
                approval_mode: settings.approvalMode || (settings.autoApprove ? 'turbo' : undefined),
                context_window: settings.contextWindow ? Number(settings.contextWindow) : undefined,
                max_reasoning_turns: settings.maxIterations ? Number(settings.maxIterations) : undefined,
                max_repair_attempts: settings.maxRepairAttempts ? Number(settings.maxRepairAttempts) : undefined,
                request_timeout_seconds: settings.requestTimeout ? Number(settings.requestTimeout) : undefined,
                max_observation_chars: settings.maxObservationChars ? Number(settings.maxObservationChars) : undefined,
                num_predict_chat: settings.numPredict ? Number(settings.numPredict) : undefined,
                enable_thinking: settings.disableThinking !== undefined ? !settings.disableThinking : undefined,
                keep_alive: settings.keepAlive ? String(settings.keepAlive) : undefined,
                num_thread: settings.numThread !== undefined ? Number(settings.numThread) : undefined,
            });

            vscode.window.showInformationMessage('LocalForge-AI: Settings saved successfully.');
            await this.updateStatus();
            await this._sendCurrentSettings();
        } catch (err: any) {
            vscode.window.showErrorMessage('LocalForge-AI: Failed to save settings — ' + (err.message || String(err)));
        }
    }

    private async _handleResetSettings() {
        const config = vscode.workspace.getConfiguration('localforge');
        const target = vscode.ConfigurationTarget.Global;
        for (const key of [
            'backendUrl', 'activeProvider', 'defaultModel', 'coordinatorModel', 'workerModel',
            'verifierModel', 'swarmMaxConcurrentWorkers', 'swarmDefaultWorkspaceMode', 'ollamaUrl',
            'contextWindow', 'maxIterations', 'maxRepairAttempts', 'approvalMode', 'autoApprove', 'requestTimeout',
            'maxObservationChars', 'streamingEnabled', 'numPredict', 'disableThinking', 'keepAlive', 'numThread'
        ]) {
            await config.update(key, undefined, target);
        }
        vscode.window.showInformationMessage('LocalForge-AI: Settings reset to defaults.');
        await this._sendCurrentSettings();
    }

    public async updateStatus() {
        if (!this._view) {
            return;
        }

        const health = await this._backendService.checkHealth();
        let models: ModelInfo[] = [];
        let providers: Record<string, ProviderStatusInfo> = {};
        let summary = null;

        if (health.ok) {
            if (health.data?.active_provider) {
                this._activeProvider = health.data.active_provider;
            }
            if (health.data?.active_model || health.data?.ollama?.active_model) {
                this._activeModel = health.data.active_model || health.data.ollama.active_model;
            }
            const folders = vscode.workspace.workspaceFolders;
            if (folders && folders.length > 0) {
                await this._backendService.setWorkspacePath(folders[0].uri.fsPath);
            }
            const catalog = await this._backendService.getModelCatalog();
            if (catalog && catalog.models) {
                models = catalog.models;
                providers = catalog.providers || {};
            } else {
                const modelsRes = await this._backendService.listModels();
                models = modelsRes.models;
                providers = modelsRes.providers || {};
            }
            summary = await this._backendService.getProjectSummary();
            await this.refreshApprovals();

            if (!this._activeSwarmId && !this._currentAbortController) {
                const swarms = await this._backendService.listSwarms(1);
                if (swarms.length > 0 && swarms[0].swarm_id) {
                    const latestSwarmId = String(swarms[0].swarm_id);
                    this._activeSwarmId = latestSwarmId;
                    const detail = await this._backendService.getSwarmDetail(latestSwarmId);
                    if (detail) {
                        await this._view.webview.postMessage({
                            type: 'swarmSnapshot',
                            swarm: detail.swarm,
                            members: detail.members,
                            board: detail.board,
                        });
                    }
                }
            }
        }

        await this._view.webview.postMessage({
            type: 'statusUpdate',
            health: health.data,
            error: health.error,
            models: models,
            providers: providers,
            summary: summary
        });
    }

    private async _handleExportSwarmLogs(data: {
        swarmId?: string;
        mode?: string;
        format?: string;
        member?: string;
        filter?: string;
        importantOnly?: boolean;
    }): Promise<void> {
        const swarmId = (data.swarmId || this._activeSwarmId || '').trim();
        if (!swarmId) {
            this._view?.webview.postMessage({
                type: 'swarmLogsExported',
                ok: false,
                error: 'No active swarm selected to export.',
            });
            return;
        }

        const mode: SwarmLogExportMode = data.mode === 'split' ? 'split' : 'single';
        const format: SwarmLogExportFormat = data.format === 'markdown' ? 'markdown' : 'json';
        const member = typeof data.member === 'string' && data.member.trim() ? data.member.trim() : undefined;
        const filter: SwarmLogFilterMode = (data.filter === 'important' || data.importantOnly === true) ? 'important' : 'raw';

        try {
            const result = await this._backendService.exportSwarmLogs(swarmId, { mode, format, member, filter });
            const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri?.fsPath;
            const defaultUri = vscode.Uri.file(
                workspaceRoot ? path.join(workspaceRoot, result.filename) : result.filename
            );
            const filters: Record<string, string[]> =
                mode === 'split'
                    ? { 'ZIP Archive': ['zip'] }
                    : format === 'markdown'
                        ? { Markdown: ['md'] }
                        : { JSON: ['json'] };

            const saveUri = await vscode.window.showSaveDialog({
                defaultUri,
                filters,
                saveLabel: 'Export Swarm Logs',
            });

            if (!saveUri) {
                this._view?.webview.postMessage({
                    type: 'swarmLogsExported',
                    ok: false,
                    cancelled: true,
                    swarmId,
                    mode,
                    format,
                    filter,
                    member: member || null,
                });
                return;
            }

            await vscode.workspace.fs.writeFile(saveUri, result.data);
            const targetPath = saveUri.fsPath || result.filename;
            vscode.window.showInformationMessage(`LocalForge-AI: Exported swarm logs to ${targetPath}`);
            this._view?.webview.postMessage({
                type: 'swarmLogsExported',
                ok: true,
                swarmId,
                mode,
                format,
                filter,
                member: member || null,
                filename: result.filename,
                path: targetPath,
            });
        } catch (err: any) {
            const errMsg = err?.message || String(err);
            vscode.window.showErrorMessage(`LocalForge-AI: Failed to export swarm logs: ${errMsg}`);
            this._view?.webview.postMessage({
                type: 'swarmLogsExported',
                ok: false,
                swarmId,
                mode,
                format,
                filter,
                member: member || null,
                error: errMsg,
            });
        }
    }

    private _getHtmlForWebview(_webview: vscode.Webview): string {
        return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Content-Security-Policy" content="default-src * 'unsafe-inline' 'unsafe-eval' data: blob:; script-src * 'unsafe-inline' 'unsafe-eval'; style-src * 'unsafe-inline';">
    <title>LocalForge-AI 3.0</title>
    <style>
        :root {
            --lf-bg: var(--vscode-sideBar-background, #181a1f);
            --lf-fg: var(--vscode-sideBar-foreground, var(--vscode-foreground, #d4d7dd));
            --lf-muted: var(--vscode-descriptionForeground, #8b949e);
            --lf-border: var(--vscode-panel-border, rgba(140, 150, 170, 0.18));
            --lf-surface: var(--vscode-editorWidget-background, rgba(255, 255, 255, 0.03));
            --lf-surface-2: var(--vscode-sideBarSectionHeader-background, rgba(255, 255, 255, 0.05));
            --lf-hover: var(--vscode-list-hoverBackground, rgba(255, 255, 255, 0.08));
            --lf-accent: var(--vscode-button-background, #2563eb);
            --lf-accent-fg: var(--vscode-button-foreground, #ffffff);
            --lf-accent-hover: var(--vscode-button-hoverBackground, #3b82f6);
            --lf-focus: var(--vscode-focusBorder, #38bdf8);
            --lf-input-bg: var(--vscode-input-background, #1f232b);
            --lf-input-fg: var(--vscode-input-foreground, #e5e7eb);
            --lf-input-border: var(--vscode-input-border, rgba(140, 150, 170, 0.24));
            --lf-user-bubble-bg: rgba(56, 189, 248, 0.10);
            --lf-user-bubble-fg: var(--lf-fg);
            --lf-assistant-bubble-bg: var(--vscode-editor-background, rgba(255, 255, 255, 0.025));
            --lf-code-bg: var(--vscode-textCodeBlock-background, rgba(0, 0, 0, 0.24));
            --lf-link: var(--vscode-textLink-foreground, #60a5fa);
            --lf-badge-bg: rgba(148, 163, 184, 0.16);
            --lf-badge-fg: var(--lf-fg);
            --lf-success: var(--vscode-testing-iconPassed, #3fb950);
            --lf-warning: var(--vscode-editorWarning-foreground, #e3b341);
            --lf-error: var(--vscode-testing-iconFailed, #f85149);
            --lf-danger: #c93b3b;
            --lf-purple: #a78bfa;
            --lf-diff-add-bg: var(--vscode-diffEditor-insertedTextBackground, rgba(63, 185, 80, 0.15));
            --lf-diff-del-bg: var(--vscode-diffEditor-removedTextBackground, rgba(248, 81, 73, 0.15));
            --lf-radius-sm: 5px;
            --lf-radius-md: 9px;
            --lf-radius-lg: 12px;
        }

        * { box-sizing: border-box; }
        html, body { height: 100%; margin: 0; padding: 0; }
        body {
            font-family: var(--vscode-font-family, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif);
            font-size: var(--vscode-font-size, 13px);
            color: var(--lf-fg);
            background-color: var(--lf-bg);
            display: flex; flex-direction: column; height: 100%; max-height: 100vh; overflow: hidden;
            -webkit-font-smoothing: antialiased;
        }
        ::-webkit-scrollbar { width: 5px; height: 5px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); border-radius: 3px; }
        button { font-family: inherit; }
        svg.lf-svg { display: block; flex-shrink: 0; }

        /* ── HEADER ── */
        .header {
            display: flex; flex-direction: column; gap: 7px;
            padding: 10px 12px 8px 12px;
            border-bottom: 1px solid var(--lf-border);
            background: linear-gradient(180deg, rgba(56,189,248,0.04) 0%, transparent 100%);
            flex-shrink: 0;
        }
        .title-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
        .app-title { font-size: 13px; font-weight: 700; display: flex; align-items: center; gap: 7px; letter-spacing: -0.01em; }
        .brand-mark {
            width: 22px; height: 22px; border-radius: 6px;
            background: linear-gradient(135deg, rgba(56,189,248,0.22), rgba(167,139,250,0.22));
            border: 1px solid rgba(96,165,250,0.35);
            color: var(--lf-link); display: inline-flex; align-items: center; justify-content: center;
        }
        .version-tag { font-size: 9.5px; font-weight: 700; padding: 1px 6px; border-radius: 999px; background: rgba(96,165,250,0.14); color: var(--lf-link); border: 1px solid rgba(96,165,250,0.3); }
        .header-actions { display: flex; align-items: center; gap: 4px; }
        .status-pill {
            display: inline-flex; align-items: center; gap: 5px; font-size: 10.5px; padding: 2px 8px;
            border-radius: 999px; font-weight: 600; cursor: pointer; white-space: nowrap;
        }
        .status-dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
        .status-pill.connected { background: rgba(63,185,80,0.14); color: var(--lf-success); border: 1px solid rgba(63,185,80,0.35); }
        .status-pill.degraded { background: rgba(227,179,65,0.14); color: var(--lf-warning); border: 1px solid rgba(227,179,65,0.38); }
        .status-pill.offline { background: rgba(248,81,73,0.14); color: var(--lf-error); border: 1px solid rgba(248,81,73,0.35); }
        .icon-btn {
            background: transparent; border: 1px solid transparent; color: var(--lf-muted); cursor: pointer;
            width: 26px; height: 26px; padding: 0; border-radius: var(--lf-radius-sm);
            display: inline-flex; align-items: center; justify-content: center;
        }
        .icon-btn:hover { background: var(--lf-hover); color: var(--lf-fg); border-color: var(--lf-border); }
        .icon-btn.active { background: var(--lf-accent); color: var(--lf-accent-fg); }
        .icon-btn.outlined { width: 28px; height: 28px; border: 1px solid var(--lf-input-border); background: var(--lf-input-bg); color: var(--lf-fg); }

        .model-row { display: flex; align-items: center; gap: 5px; }
        .provider-select-wrap { position: relative; width: 102px; flex-shrink: 0; display: flex; align-items: center; }
        .model-select-wrap { position: relative; flex: 1; min-width: 0; display: flex; align-items: center; }
        .model-select {
            width: 100%; height: 28px; background: var(--lf-input-bg); color: var(--lf-input-fg);
            border: 1px solid var(--lf-input-border); padding: 0 22px 0 8px; border-radius: var(--lf-radius-sm);
            font-family: inherit; font-size: 11px; font-weight: 500; cursor: pointer; appearance: none;
            text-overflow: ellipsis; overflow: hidden; white-space: nowrap;
        }
        .select-chevron { position: absolute; right: 6px; pointer-events: none; color: var(--lf-muted); }

        .workspace-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 10.5px; color: var(--lf-muted); }
        .workspace-left { display: flex; align-items: center; gap: 5px; min-width: 0; flex: 1; }
        .workspace-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .usage-pill { font-size: 10px; font-family: var(--vscode-editor-font-family, monospace); padding: 1px 7px; border-radius: 999px; background: var(--lf-surface-2); border: 1px solid var(--lf-border); color: var(--lf-muted); flex-shrink: 0; }

        /* ── SEGMENTED TABS (ANTIGRAVITY STYLE) ── */
        .nav-tabs {
            display: flex; gap: 3px; padding: 3px; background: var(--lf-surface-2);
            border: 1px solid var(--lf-border); border-radius: 8px;
        }
        .nav-tab {
            flex: 1; background: transparent; border: none; color: var(--lf-muted);
            border-radius: 6px; padding: 5px 6px; font-size: 11px; font-weight: 600; cursor: pointer;
            display: inline-flex; align-items: center; justify-content: center; gap: 5px;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        .nav-tab:hover { color: var(--lf-fg); background: var(--lf-hover); }
        .nav-tab.active { background: var(--lf-bg); color: var(--lf-fg); box-shadow: 0 1px 3px rgba(0,0,0,0.25); }
        .tab-badge { font-size: 9.5px; padding: 0 5px; border-radius: 999px; background: rgba(96,165,250,0.18); color: var(--lf-link); font-weight: 700; }

        .diagnostics-banner { padding: 7px 9px; border-radius: var(--lf-radius-sm); font-size: 11px; display: none; word-break: break-word; }
        .diagnostics-banner.warning { display: block; background: rgba(227,179,65,0.11); color: var(--lf-warning); border: 1px solid rgba(227,179,65,0.3); border-left: 3px solid var(--lf-warning); }
        .diagnostics-banner.error { display: block; background: rgba(248,81,73,0.11); color: var(--lf-error); border: 1px solid rgba(248,81,73,0.3); border-left: 3px solid var(--lf-error); }

        .activity-bar { display: none; align-items: center; gap: 7px; padding: 5px 8px; background: var(--lf-surface); border: 1px solid var(--lf-border); border-left: 3px solid var(--lf-link); border-radius: var(--lf-radius-sm); font-size: 11px; }
        .activity-bar.active { display: flex; }
        .activity-spinner { width: 11px; height: 11px; border: 1.8px solid rgba(148,163,184,0.3); border-top-color: var(--lf-link); border-radius: 50%; animation: lf-spin 0.8s linear infinite; flex-shrink: 0; }
        @keyframes lf-spin { to { transform: rotate(360deg); } }
        .phase-badge { background: rgba(96,165,250,0.18); color: var(--lf-link); padding: 1px 6px; border-radius: 4px; font-size: 9.5px; font-weight: 700; letter-spacing: 0.3px; flex-shrink: 0; }
        #activityMsg { color: var(--lf-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }

        .view-container { display: flex; flex-direction: column; flex: 1; min-height: 0; overflow: hidden; }
        .chat-container { flex: 1; min-height: 0; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 12px; }

        /* ── WELCOME CARD ── */
        .welcome-card { background: var(--lf-surface); border: 1px solid var(--lf-border); border-radius: var(--lf-radius-lg); padding: 14px; font-size: 12px; line-height: 1.5; display: flex; flex-direction: column; gap: 11px; }
        .welcome-hero { display: flex; align-items: flex-start; gap: 10px; }
        .welcome-icon { width: 32px; height: 32px; border-radius: 9px; background: linear-gradient(135deg, rgba(56,189,248,0.2), rgba(167,139,250,0.2)); border: 1px solid rgba(96,165,250,0.3); color: var(--lf-link); display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
        .welcome-card h3 { margin: 0 0 2px 0; font-size: 13.5px; font-weight: 700; }
        .welcome-sub { font-size: 11.5px; color: var(--lf-muted); }
        .welcome-features { display: flex; flex-direction: column; gap: 5px; padding: 9px 10px; background: var(--lf-surface-2); border-radius: var(--lf-radius-md); border: 1px solid var(--lf-border); font-size: 11.5px; }
        .welcome-prompts-label { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; color: var(--lf-muted); margin-bottom: 5px; }
        .starter-chips { display: flex; flex-wrap: wrap; gap: 6px; }
        .starter-chip { background: var(--lf-surface-2); border: 1px solid var(--lf-border); color: var(--lf-fg); border-radius: 999px; padding: 4px 10px; font-size: 11px; cursor: pointer; }
        .starter-chip:hover { background: var(--lf-hover); border-color: var(--lf-link); }

        /* ── CHAT MESSAGES ── */
        .msg-row { display: flex; flex-direction: column; gap: 4px; width: 100%; min-width: 0; }
        .msg-row.user-msg { align-items: flex-end; }
        .msg-row.assistant-msg { align-items: stretch; }
        .msg-role-tag { display: inline-flex; align-items: center; gap: 6px; font-size: 10.5px; font-weight: 600; color: var(--lf-muted); padding: 0 2px; }
        .msg-bubble { border-radius: var(--lf-radius-lg); padding: 10px 12px; font-size: 12.5px; line-height: 1.55; word-wrap: break-word; overflow-wrap: break-word; min-width: 0; max-width: 100%; }
        .user-msg .msg-bubble { max-width: 92%; background: var(--lf-user-bubble-bg); color: var(--lf-user-bubble-fg); border: 1px solid rgba(56,189,248,0.28); padding: 8px 12px; }
        .assistant-msg .msg-bubble { background: var(--lf-assistant-bubble-bg); border: 1px solid var(--lf-border); }
        .msg-bubble .md-p { margin: 0 0 8px 0; }
        .msg-bubble .md-p:last-child { margin-bottom: 0; }
        .msg-bubble .md-h { margin: 10px 0 5px 0; font-weight: 600; line-height: 1.3; }
        .msg-bubble .md-list { margin: 4px 0 8px 0; padding-left: 18px; }
        .msg-bubble .md-quote { margin: 6px 0; padding: 4px 10px; border-left: 3px solid var(--lf-link); background: var(--lf-surface-2); color: var(--lf-muted); }
        .msg-bubble .md-hr { border: none; border-top: 1px solid var(--lf-border); margin: 10px 0; }
        .route-chip { display: inline-flex; align-items: center; gap: 5px; font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px; margin-bottom: 6px; background: var(--lf-badge-bg); color: var(--lf-badge-fg); border: 1px solid var(--lf-border); }
        .route-chip.swarm { background: rgba(56,189,248,0.14); color: var(--lf-link); border-color: rgba(56,189,248,0.35); }
        .code-block-container { margin: 8px 0; border: 1px solid var(--lf-border); border-radius: var(--lf-radius-md); overflow: hidden; background: var(--lf-code-bg); }
        .code-header { display: flex; justify-content: space-between; align-items: center; background: var(--lf-surface-2); border-bottom: 1px solid var(--lf-border); padding: 4px 10px; font-size: 10.5px; color: var(--lf-muted); font-family: var(--vscode-editor-font-family, monospace); }
        .copy-btn { display: inline-flex; align-items: center; gap: 4px; background: transparent; border: 1px solid var(--lf-border); color: var(--lf-fg); cursor: pointer; font-size: 10.5px; padding: 2px 7px; border-radius: var(--lf-radius-sm); }
        pre { margin: 0; padding: 9px 11px; overflow-x: auto; font-family: var(--vscode-editor-font-family, Consolas, monospace); font-size: 11.5px; line-height: 1.45; }
        .inline-code { background: var(--lf-code-bg); border: 1px solid var(--lf-border); padding: 1px 4px; border-radius: 3px; font-family: var(--vscode-editor-font-family, Consolas, monospace); font-size: 11.5px; }
        .cursor-blink { display: inline-block; width: 2px; height: 13px; background: var(--lf-link); margin-left: 2px; vertical-align: middle; animation: blink 0.9s infinite; }
        @keyframes blink { 0%, 50% { opacity: 1; } 51%, 100% { opacity: 0; } }

        /* ── INLINE SWARM MISSION CARD + STEPS + THINKING + TOOLS ── */
        .swarm-inline-card {
            margin: 6px 0; background: linear-gradient(180deg, rgba(56,189,248,0.06) 0%, var(--lf-surface-2) 100%);
            border: 1px solid rgba(56,189,248,0.28); border-radius: var(--lf-radius-md);
            padding: 9px 11px; display: flex; flex-direction: column; gap: 7px;
        }
        .swarm-inline-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
        .swarm-inline-title { font-size: 12px; font-weight: 700; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .swarm-inline-chips { display: flex; flex-wrap: wrap; gap: 4px; }
        .agent-chip {
            display: inline-flex; align-items: center; gap: 4px; font-size: 10.5px;
            padding: 2px 7px; border-radius: 999px; background: var(--lf-bg); border: 1px solid var(--lf-border);
            font-family: var(--vscode-editor-font-family, monospace); cursor: pointer;
        }
        .agent-chip:hover { border-color: var(--lf-link); }
        .agent-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--lf-muted); }
        .agent-dot.working { background: var(--lf-link); animation: lf-pulse 1.2s infinite; }
        .agent-dot.waiting { background: var(--lf-success); }
        .agent-dot.stopped { background: var(--lf-warning); }
        .swarm-inline-links { display: flex; gap: 8px; font-size: 11px; }

        .thinking-box { margin: 6px 0; background: var(--lf-surface-2); border: 1px solid var(--lf-border); border-left: 3px solid var(--lf-purple); border-radius: var(--lf-radius-md); overflow: hidden; font-size: 11.5px; }
        .thinking-header { display: flex; align-items: center; gap: 6px; padding: 6px 9px; cursor: pointer; user-select: none; font-weight: 600; }
        .thinking-label { color: var(--lf-purple); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.4px; }
        .thinking-pulse { width: 6px; height: 6px; border-radius: 50%; background: var(--lf-purple); animation: lf-pulse 1.4s infinite; }
        @keyframes lf-pulse { 0%, 100% { opacity: 0.4; } 50% { opacity: 1; } }
        .thinking-chevron { margin-left: auto; color: var(--lf-muted); }
        .thinking-box.collapsed .thinking-body { display: none; }
        .thinking-body { padding: 8px 10px; max-height: 180px; overflow-y: auto; border-top: 1px solid var(--lf-border); background: var(--lf-code-bg); }
        .thinking-text { color: var(--lf-muted); white-space: pre-wrap; line-height: 1.45; font-family: var(--vscode-editor-font-family, monospace); font-size: 11px; }

        .steps-card, .plan-card, .report-card { background: var(--lf-surface-2); border: 1px solid var(--lf-border); border-left: 3px solid var(--lf-link); border-radius: var(--lf-radius-md); padding: 9px 11px; font-size: 11.5px; margin: 6px 0; display: flex; flex-direction: column; gap: 5px; }
        .report-card { border-left-color: var(--lf-success); }
        .card-title-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11.5px; font-weight: 700; }
        .step-row { display: flex; align-items: flex-start; gap: 7px; font-size: 11.5px; padding: 2px 0; line-height: 1.35; }
        .step-icon { width: 14px; text-align: center; font-weight: 700; flex-shrink: 0; margin-top: 1px; }
        .step-row.done { color: var(--lf-fg); }
        .step-row.done .step-icon { color: var(--lf-success); }
        .step-row.in_progress { color: var(--lf-fg); font-weight: 600; }
        .step-row.in_progress .step-icon { color: var(--lf-link); }
        .step-row.failed .step-icon { color: var(--lf-error); }
        .step-row.pending { color: var(--lf-muted); }

        .meta-kv { display: flex; flex-direction: column; gap: 2px; font-size: 11.5px; }
        .meta-label { font-size: 10px; font-weight: 600; text-transform: uppercase; color: var(--lf-muted); }
        .file-chip-list { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 2px; }
        .file-chip { background: var(--lf-code-bg); border: 1px solid var(--lf-border); border-radius: 4px; padding: 1px 6px; font-family: var(--vscode-editor-font-family, monospace); font-size: 10.5px; word-break: break-all; }

        /* ── TOOL PILLS (ANTIGRAVITY EXPANDABLE) ── */
        .tool-pill { display: flex; flex-direction: column; background: var(--lf-surface-2); border: 1px solid var(--lf-border); border-left: 3px solid var(--lf-muted); border-radius: var(--lf-radius-sm); padding: 5px 8px; font-size: 11px; font-family: var(--vscode-editor-font-family, monospace); margin: 3px 0; cursor: pointer; }
        .tool-pill:hover { background: var(--lf-hover); }
        .tool-pill-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; width: 100%; }
        .tool-pill-main { display: flex; align-items: center; gap: 6px; min-width: 0; flex: 1; overflow: hidden; }
        .tool-name { font-weight: 600; flex-shrink: 0; }
        .tool-arg { color: var(--lf-muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .tool-status { flex-shrink: 0; display: inline-flex; align-items: center; }
        .tool-output { display: none; margin-top: 5px; padding-top: 5px; border-top: 1px solid var(--lf-border); color: var(--lf-muted); font-size: 10.5px; white-space: pre-wrap; max-height: 120px; overflow-y: auto; }
        .tool-pill.expanded .tool-output { display: block; }
        .tool-pill.ok { border-left-color: var(--lf-success); }
        .tool-pill.ok .tool-status { color: var(--lf-success); }
        .tool-pill.fail { border-left-color: var(--lf-error); }
        .tool-pill.fail .tool-status { color: var(--lf-error); }
        .agent-error-box { color: var(--lf-error); margin-top: 8px; padding: 8px 10px; background: rgba(248,81,73,0.1); border: 1px solid rgba(248,81,73,0.3); border-left: 3px solid var(--lf-error); border-radius: var(--lf-radius-sm); font-size: 11.5px; }

        /* ── SWARM & BOARD PANELS ── */
        .panel-scroll { flex: 1; min-height: 0; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
        .swarm-summary-card { background: var(--lf-surface); border: 1px solid var(--lf-border); border-left: 3px solid var(--lf-link); border-radius: var(--lf-radius-md); padding: 10px 12px; display: flex; flex-direction: column; gap: 7px; }
        .swarm-header-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
        .swarm-title { font-size: 12.5px; font-weight: 700; }
        .swarm-goal { font-size: 11px; color: var(--lf-muted); line-height: 1.45; }
        .progress-track { height: 4px; background: var(--lf-surface-2); border-radius: 999px; overflow: hidden; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, var(--lf-link), var(--lf-success)); transition: width 0.25s ease; width: 0%; }

        .roster-card { background: var(--lf-surface); border: 1px solid var(--lf-border); border-radius: var(--lf-radius-md); padding: 9px 10px; display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }
        .roster-card.inspecting { border-color: rgba(56,189,248,0.55); box-shadow: 0 0 0 1px rgba(56,189,248,0.28); }
        .roster-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
        .roster-id { display: flex; align-items: center; gap: 7px; min-width: 0; }
        .roster-avatar { width: 22px; height: 22px; border-radius: 6px; background: rgba(96,165,250,0.16); color: var(--lf-link); font-size: 10px; font-weight: 700; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; text-transform: uppercase; }
        .roster-name { font-weight: 700; font-size: 12px; font-family: var(--vscode-editor-font-family, monospace); }
        .roster-role { font-size: 10.5px; color: var(--lf-muted); }
        .roster-meta { font-size: 10.5px; color: var(--lf-muted); display: flex; flex-wrap: wrap; gap: 6px; align-items: center; justify-content: space-between; }
        .roster-pills { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
        .mini-pill { padding: 1px 6px; border-radius: 4px; background: var(--lf-surface-2); border: 1px solid var(--lf-border); font-family: var(--vscode-editor-font-family, monospace); font-size: 10px; }
        .state-badge { font-size: 9.5px; font-weight: 700; text-transform: uppercase; padding: 2px 7px; border-radius: 999px; }
        .state-badge.working, .state-badge.running { background: rgba(56,189,248,0.16); color: var(--lf-link); border: 1px solid rgba(56,189,248,0.38); }
        .state-badge.waiting, .state-badge.completed { background: rgba(63,185,80,0.16); color: var(--lf-success); border: 1px solid rgba(63,185,80,0.35); }
        .state-badge.stopped, .state-badge.cancelled { background: rgba(227,179,65,0.16); color: var(--lf-warning); border: 1px solid rgba(227,179,65,0.35); }
        .state-badge.killed, .state-badge.failed { background: rgba(248,81,73,0.14); color: var(--lf-error); border: 1px solid rgba(248,81,73,0.3); }

        .log-drawer { background: var(--lf-code-bg); border: 1px solid rgba(56,189,248,0.45); border-radius: var(--lf-radius-md); padding: 8px 10px; font-family: var(--vscode-editor-font-family, monospace); font-size: 11px; flex-shrink: 0; min-height: 180px; max-height: 300px; overflow-y: auto; display: none; flex-direction: column; gap: 5px; box-shadow: 0 6px 18px rgba(0,0,0,0.32); }
        .log-drawer.active { display: flex; }
        .log-drawer-head { position: sticky; top: 0; background: var(--lf-code-bg); display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; font-weight: 700; padding: 2px 0 6px 0; border-bottom: 1px solid var(--lf-border); z-index: 2; }
        .log-drawer-actions { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
        .swarm-toolbar { display: flex; flex-direction: column; gap: 5px; }
        .swarm-toolbar-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; }
        .swarm-export-bar { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
        .export-btn { background: var(--lf-surface-2); border: 1px solid var(--lf-border); color: var(--lf-fg); border-radius: var(--lf-radius-sm); padding: 2px 7px; font-size: 10px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 3px; white-space: nowrap; }
        .export-btn:hover:not(:disabled) { border-color: var(--lf-link); color: var(--lf-link); background: rgba(56,189,248,0.08); }
        .export-btn:disabled { opacity: 0.45; cursor: not-allowed; }
        .export-filter-toggle { display: inline-flex; align-items: center; gap: 4px; font-size: 10px; color: var(--lf-muted); cursor: pointer; user-select: none; padding: 2px 6px; border-radius: var(--lf-radius-sm); border: 1px solid var(--lf-border); background: var(--lf-surface); }
        .export-filter-toggle:hover { color: var(--lf-fg); border-color: var(--lf-link); }
        .export-filter-toggle input { margin: 0; cursor: pointer; accent-color: var(--lf-link); }
        .swarm-export-status { font-size: 10px; color: var(--lf-muted); min-height: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .swarm-export-status.ok { color: var(--lf-success); }
        .swarm-export-status.err { color: var(--lf-error); }
        .board-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
        .log-entry { padding: 3px 5px; border-radius: 4px; background: rgba(255,255,255,0.02); border-left: 2px solid var(--lf-border); line-height: 1.35; }
        .log-entry.ok { border-left-color: var(--lf-success); }
        .log-entry.fail { border-left-color: var(--lf-error); }
        .log-entry.thought { border-left-color: var(--lf-purple); color: var(--lf-muted); font-style: italic; }

        .board-filters { display: flex; gap: 4px; flex-wrap: wrap; }
        .board-filter-btn { background: var(--lf-surface-2); border: 1px solid var(--lf-border); color: var(--lf-muted); border-radius: 999px; padding: 2px 9px; font-size: 10.5px; cursor: pointer; }
        .board-filter-btn.active { background: var(--lf-accent); color: var(--lf-accent-fg); border-color: var(--lf-accent); }
        .board-msg { background: var(--lf-surface); border: 1px solid var(--lf-border); border-radius: var(--lf-radius-md); padding: 8px 10px; display: flex; flex-direction: column; gap: 4px; font-size: 11.5px; line-height: 1.45; transition: border-color 0.2s; }
        .board-msg.done-msg { border-left: 3px solid var(--lf-success); }
        .board-msg.highlight { border-color: var(--lf-link); box-shadow: 0 0 0 1px var(--lf-link); }
        .board-msg-head { display: flex; align-items: center; justify-content: space-between; font-size: 10.5px; color: var(--lf-muted); }
        .board-seq { font-weight: 700; color: var(--lf-link); font-family: var(--vscode-editor-font-family, monospace); cursor: pointer; }
        .mention-tag { background: rgba(56,189,248,0.16); color: var(--lf-link); padding: 0 4px; border-radius: 3px; font-weight: 600; }
        .done-tag { background: rgba(63,185,80,0.2); color: var(--lf-success); padding: 0 5px; border-radius: 3px; font-weight: 700; font-size: 10px; }

        /* ── APPROVALS PANEL ── */
        .approval-panel { display: none; flex-direction: column; gap: 8px; max-height: 235px; overflow-y: auto; padding: 8px 12px; border-top: 1px solid var(--lf-border); background: var(--lf-surface-2); flex-shrink: 0; }
        .approval-panel.active { display: flex; }
        .approval-panel-title { font-size: 10.5px; font-weight: 700; text-transform: uppercase; color: var(--lf-warning); }
        .approval-card { background: var(--lf-bg); border: 1px solid rgba(227,179,65,0.45); border-left: 3px solid var(--lf-warning); border-radius: var(--lf-radius-md); padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }
        .approval-header { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; font-weight: 600; }
        .approval-target { display: flex; align-items: center; gap: 6px; min-width: 0; overflow: hidden; }
        .approval-target-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-family: var(--vscode-editor-font-family, monospace); }
        .op-badge { background: rgba(227,179,65,0.16); color: var(--lf-warning); border: 1px solid rgba(227,179,65,0.32); padding: 1px 5px; border-radius: 3px; font-size: 9.5px; }
        .diff-stats { font-family: var(--vscode-editor-font-family, monospace); font-size: 10.5px; flex-shrink: 0; }
        .stat-add { color: var(--lf-success); }
        .stat-del { color: var(--lf-error); }
        .approval-desc { font-size: 11px; color: var(--lf-muted); }
        .approval-diff { background: var(--lf-code-bg); border: 1px solid var(--lf-border); border-radius: var(--lf-radius-sm); padding: 6px 8px; max-height: 105px; overflow: auto; font-family: var(--vscode-editor-font-family, monospace); font-size: 11px; white-space: pre; }
        .diff-line-add { color: var(--lf-success); background: var(--lf-diff-add-bg); display: block; }
        .diff-line-del { color: var(--lf-error); background: var(--lf-diff-del-bg); display: block; }
        .approval-actions { display: flex; gap: 6px; }
        .btn-approve, .btn-reject, .btn-diff { border-radius: var(--lf-radius-sm); padding: 5px 9px; cursor: pointer; font-size: 11px; font-weight: 600; display: inline-flex; align-items: center; justify-content: center; gap: 4px; }
        .btn-approve { flex: 1; background: #238636; color: #ffffff; border: 1px solid rgba(255,255,255,0.1); }
        .btn-reject { flex: 1; background: rgba(248,81,73,0.14); color: var(--lf-error); border: 1px solid rgba(248,81,73,0.4); }
        .btn-diff { background: transparent; border: 1px solid var(--lf-border); color: var(--lf-fg); }

        /* ── CONTEXT INDICATOR & WARNING BANNER ── */
        .context-pill { font-size: 10px; display: none; align-items: center; gap: 4px; }
        .context-pill.warning { background: rgba(227,179,65,0.16); color: var(--lf-warning); border-color: rgba(227,179,65,0.45); font-weight: 600; }
        .context-pill.critical { background: rgba(248,81,73,0.16); color: var(--lf-error); border-color: rgba(248,81,73,0.48); font-weight: 700; }
        .context-warning-banner {
            display: none; flex-direction: column; gap: 6px; padding: 8px 12px;
            border-top: 1px solid var(--lf-border); flex-shrink: 0; font-size: 11.5px;
        }
        .context-warning-banner.active { display: flex; }
        .context-warning-banner.warning {
            background: rgba(227, 179, 65, 0.12);
            border-top-color: rgba(227, 179, 65, 0.45);
            border-left: 3px solid var(--lf-warning);
        }
        .context-warning-banner.warning .context-warning-title { color: var(--lf-warning); }
        .context-warning-banner.critical {
            background: rgba(248, 81, 73, 0.14);
            border-top-color: rgba(248, 81, 73, 0.5);
            border-left: 3px solid var(--lf-error);
        }
        .context-warning-banner.critical .context-warning-title { color: var(--lf-error); }
        .context-warning-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
        .context-warning-title { font-weight: 700; font-size: 11px; text-transform: uppercase; letter-spacing: 0.3px; }
        .context-warning-stats { font-family: var(--vscode-editor-font-family, monospace); font-size: 10.5px; color: var(--lf-muted); margin-left: auto; }
        .context-warning-dismiss {
            background: transparent; border: none; color: var(--lf-muted); cursor: pointer;
            font-size: 15px; line-height: 1; padding: 0 4px; border-radius: 3px;
        }
        .context-warning-dismiss:hover { background: var(--lf-hover); color: var(--lf-fg); }
        .context-warning-msg { font-size: 11.5px; line-height: 1.4; color: var(--lf-fg); }
        .context-warning-actions { display: flex; align-items: center; gap: 8px; }
        .context-warning-new-btn {
            background: var(--lf-accent); color: var(--lf-accent-fg); border: none;
            border-radius: var(--lf-radius-sm); padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
        }
        .context-warning-new-btn:hover { background: var(--lf-accent-hover); }
        .context-warning-banner.critical .context-warning-new-btn { background: var(--lf-danger); color: #ffffff; }

        /* ── FOOTER & SLASH MENU ── */
        .footer { position: relative; padding: 8px 12px 10px 12px; border-top: 1px solid var(--lf-border); background: var(--lf-bg); display: flex; flex-direction: column; gap: 6px; flex-shrink: 0; }
        .slash-menu {
            display: none; position: absolute; left: 12px; right: 12px; bottom: 100%; margin-bottom: 4px;
            background: var(--lf-bg); border: 1px solid var(--lf-border); border-radius: var(--lf-radius-md);
            box-shadow: 0 8px 24px rgba(0,0,0,0.45); overflow: hidden; z-index: 20;
        }
        .slash-menu.active { display: block; }
        .slash-item { display: flex; align-items: center; justify-content: space-between; padding: 7px 10px; font-size: 11.5px; cursor: pointer; border-bottom: 1px solid var(--lf-border); }
        .slash-item:last-child { border-bottom: none; }
        .slash-item:hover, .slash-item.selected { background: var(--lf-hover); }
        .slash-cmd { font-weight: 700; color: var(--lf-link); font-family: var(--vscode-editor-font-family, monospace); }
        .slash-desc { color: var(--lf-muted); font-size: 11px; }

        .composer-box { display: flex; flex-direction: column; background: var(--lf-input-bg); border: 1px solid var(--lf-input-border); border-radius: var(--lf-radius-md); padding: 6px 8px; gap: 6px; }
        .composer-box:focus-within { border-color: var(--lf-focus); outline: 1px solid var(--lf-focus); }
        .chat-input { width: 100%; resize: none; min-height: 38px; max-height: 140px; background: transparent; color: var(--lf-input-fg); border: none; padding: 2px; font-family: inherit; font-size: 12.5px; line-height: 1.45; overflow-y: auto; }
        .chat-input:focus { outline: none; }
        .composer-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
        .mode-toggle { display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap; }
        .mode-btn { background: var(--lf-surface-2); border: 1px solid var(--lf-border); color: var(--lf-muted); padding: 2px 9px; font-size: 10.5px; font-weight: 600; border-radius: 999px; cursor: pointer; }
        .mode-btn:hover, .mode-btn.active { color: var(--lf-link); border-color: rgba(56,189,248,0.5); background: rgba(56,189,248,0.1); }
        .approval-seg { display: inline-flex; align-items: center; background: var(--lf-surface-2); border: 1px solid var(--lf-border); border-radius: 999px; padding: 1px; gap: 1px; }
        .ap-btn { background: transparent; border: none; color: var(--lf-muted); padding: 2px 7px; font-size: 10px; font-weight: 600; border-radius: 999px; cursor: pointer; transition: 0.12s; }
        .ap-btn:hover { color: var(--lf-fg); }
        .ap-btn.active[data-mode="manual"] { background: rgba(227,179,65,0.2); color: var(--lf-warning); }
        .ap-btn.active[data-mode="auto"] { background: rgba(56,189,248,0.2); color: var(--lf-link); }
        .ap-btn.active[data-mode="turbo"] { background: rgba(167,139,250,0.22); color: #c4b5fd; }
        .primary-btn { background: var(--lf-accent); color: var(--lf-accent-fg); border: none; border-radius: var(--lf-radius-sm); padding: 5px 12px; height: 28px; cursor: pointer; font-weight: 600; font-size: 11.5px; display: inline-flex; align-items: center; gap: 5px; }
        .primary-btn.stop { background: var(--lf-danger); color: #ffffff; }
        .action-row { display: flex; align-items: center; justify-content: space-between; font-size: 11px; color: var(--lf-muted); }
        .composer-hint { font-size: 10.5px; color: var(--lf-muted); }
        .link-btn { background: none; border: none; color: var(--lf-muted); cursor: pointer; padding: 2px 4px; font-size: 11px; }
        .link-btn:hover { color: var(--lf-link); }

        /* ── SETTINGS VIEW ── */
        #settingsView { display: none; flex-direction: column; flex: 1 1 0; min-height: 0; height: 100%; overflow: hidden; }
        #settingsView.active { display: flex; }
        .settings-nav-bar { display: flex; align-items: center; justify-content: space-between; padding: 8px 12px; border-bottom: 1px solid var(--lf-border); flex-shrink: 0; }
        .btn-back-chat { background: transparent; border: 1px solid var(--lf-border); color: var(--lf-fg); border-radius: var(--lf-radius-sm); padding: 4px 9px; font-size: 11px; cursor: pointer; display: inline-flex; align-items: center; gap: 5px; }
        .settings-page-title { font-size: 11px; font-weight: 600; color: var(--lf-muted); text-transform: uppercase; }
        .settings-scroll-container { flex: 1 1 0; min-height: 0; overflow-y: auto; padding: 12px; display: block; }
        .cfg-card { background: var(--lf-surface); border: 1px solid var(--lf-border); border-radius: var(--lf-radius-md); margin-bottom: 12px; overflow: hidden; }
        .cfg-card-header { padding: 7px 11px; background: var(--lf-surface-2); border-bottom: 1px solid var(--lf-border); font-size: 10.5px; font-weight: 700; text-transform: uppercase; display: flex; align-items: center; justify-content: space-between; }
        .cfg-card-body { padding: 10px 11px; display: flex; flex-direction: column; gap: 10px; }
        .cfg-item { display: flex; flex-direction: column; gap: 4px; }
        .cfg-item-inline { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
        .cfg-label { font-size: 11.5px; font-weight: 500; display: inline-flex; align-items: center; gap: 6px; }
        .badge-tag { font-size: 9px; padding: 1px 5px; border-radius: 3px; font-weight: 600; text-transform: uppercase; }
        .badge-tag.adv { background: rgba(96,165,250,0.16); color: var(--lf-link); border: 1px solid rgba(96,165,250,0.35); }
        .badge-tag.danger { background: rgba(248,81,73,0.16); color: var(--lf-error); border: 1px solid rgba(248,81,73,0.38); }
        .badge-tag.rec { background: rgba(63,185,80,0.15); color: var(--lf-success); border: 1px solid rgba(63,185,80,0.35); }
        .cfg-help { font-size: 10.5px; color: var(--lf-muted); line-height: 1.35; }
        .cfg-input-text { background: var(--lf-input-bg); color: var(--lf-input-fg); border: 1px solid var(--lf-input-border); border-radius: var(--lf-radius-sm); padding: 5px 8px; font-size: 11.5px; font-family: inherit; width: 100%; }
        .range-box { display: flex; align-items: center; gap: 8px; }
        .range-box input[type="range"] { flex: 1; min-width: 0; }
        .range-box input[type="number"] { width: 64px; background: var(--lf-input-bg); color: var(--lf-input-fg); border: 1px solid var(--lf-input-border); border-radius: var(--lf-radius-sm); padding: 3px 6px; font-size: 11px; text-align: right; }
        .range-unit { font-size: 10px; color: var(--lf-muted); min-width: 24px; }
        .switch { position: relative; display: inline-block; width: 34px; height: 18px; flex-shrink: 0; }
        .switch input { opacity: 0; width: 0; height: 0; }
        .slider-round { position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0; background: rgba(128,128,128,0.38); border: 1px solid var(--lf-border); transition: 0.18s; border-radius: 18px; }
        .slider-round:before { position: absolute; content: ""; height: 12px; width: 12px; left: 2px; bottom: 2px; background: #fff; transition: 0.18s; border-radius: 50%; }
        input:checked + .slider-round { background: var(--lf-accent); border-color: var(--lf-accent); }
        input:checked + .slider-round:before { transform: translateX(16px); }
        .settings-bottom-bar { padding: 8px 12px 10px 12px; border-top: 1px solid var(--lf-border); display: flex; flex-direction: column; gap: 5px; flex-shrink: 0; }
        .settings-btn-row { display: flex; gap: 8px; }
        .btn-save-cfg { flex: 2; background: var(--lf-accent); color: var(--lf-accent-fg); border: none; border-radius: var(--lf-radius-sm); padding: 7px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; }
        .btn-reset-cfg { flex: 1; background: transparent; border: 1px solid var(--lf-border); color: var(--lf-fg); border-radius: var(--lf-radius-sm); padding: 7px 10px; font-size: 11px; cursor: pointer; }
        .cfg-feedback { font-size: 11px; text-align: center; min-height: 15px; color: var(--lf-success); }
    </style>
</head>
<body>
    <!-- ── TOP GLOBAL HEADER ── -->
    <div class="header">
        <div class="title-row">
            <div class="app-title">
                <span class="brand-mark" aria-hidden="true">
                    <svg class="lf-svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M4 19h16" /><path d="M4 15l4-8h8l4 8" /><path d="M9 11h6" /><circle cx="12" cy="7" r="1.4" fill="currentColor" />
                    </svg>
                </span>
                <span>LocalForge-AI</span>
                <span class="version-tag">3.0</span>
            </div>
            <div class="header-actions">
                <div id="statusPill" class="status-pill offline" title="Click to re-check LocalForge status">
                    <span class="status-dot"></span>
                    <span id="statusText">Checking...</span>
                </div>
                <button id="newChatBtn" class="icon-btn" title="New Conversation">
                    <svg class="lf-svg" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M8 3v10M3 8h10" /></svg>
                </button>
                <button id="settingsNavBtn" class="icon-btn" title="Configure Providers & Swarm Settings">
                    <svg class="lf-svg" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="8" cy="8" r="2.2" />
                        <path d="M8 1.5v1.6M8 12.9v1.6M2.9 3.9l1.1 1.1M12 12l1.1 1.1M1.5 8h1.6M12.9 8h1.6M2.9 12.1L4 11M12 4l1.1-1.1" />
                    </svg>
                </button>
            </div>
        </div>

        <div class="model-row" id="headerModelRow">
            <div class="provider-select-wrap">
                <select id="providerSelector" class="model-select" aria-label="Select LLM provider">
                    <option value="deepseek">DeepSeek</option>
                    <option value="gemini">Gemini</option>
                    <option value="openai">OpenAI</option>
                    <option value="anthropic">Anthropic</option>
                    <option value="openrouter">OpenRouter</option>
                    <option value="ollama">Ollama</option>
                </select>
                <svg class="lf-svg select-chevron" width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 6l4 4 4-4" /></svg>
            </div>
            <div class="model-select-wrap">
                <select id="modelSelector" class="model-select" aria-label="Select LLM model">
                    <option value="deepseek:deepseek-chat">deepseek-chat</option>
                    <option value="deepseek:deepseek-reasoner">deepseek-reasoner</option>
                    <option value="ollama:granite4.2:3b">granite4.2:3b</option>
                </select>
                <svg class="lf-svg select-chevron" width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 6l4 4 4-4" /></svg>
            </div>
            <button id="refreshBtn" class="icon-btn outlined" title="Refresh Status & Models">
                <svg class="lf-svg" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M13.5 8a5.5 5.5 0 1 1-1.3-3.55" /><path d="M13.5 2.5v2.75h-2.75" /></svg>
            </button>
        </div>

        <div id="workspaceRow" class="workspace-row" title="Active Workspace">
            <div class="workspace-left">
                <svg class="lf-svg" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M1.5 3.5a1 1 0 0 1 1-1h3.8l1.2 1.5h6a1 1 0 0 1 1 1v7.5a1 1 0 0 1-1 1h-11a1 1 0 0 1-1-1V3.5z" /></svg>
                <span id="workspaceBadge" class="workspace-text">Scanning workspace...</span>
            </div>
            <span id="contextIndicator" class="usage-pill context-pill" title="Estimated context window usage">Ctx 0%</span>
            <span id="usageBadge" class="usage-pill" title="Session & Swarm Usage">0 tok · $0.000</span>
        </div>

        <div class="nav-tabs" id="navTabs">
            <button id="tabChat" class="nav-tab active" type="button">Chat</button>
            <button id="tabSwarm" class="nav-tab" type="button">Swarm <span id="swarmCountBadge" class="tab-badge">0</span></button>
            <button id="tabBoard" class="nav-tab" type="button">Board <span id="boardCountBadge" class="tab-badge">0</span></button>
        </div>

        <div id="diagnosticsBanner" class="diagnostics-banner"></div>
        <div id="activityBar" class="activity-bar">
            <span class="activity-spinner" aria-hidden="true"></span>
            <span id="activityPhase" class="phase-badge">PLAN</span>
            <span id="activityMsg">Initializing...</span>
        </div>
    </div>

    <!-- ── CHAT VIEW ── -->
    <div id="chatView" class="view-container">
        <div class="chat-container" id="chatContainer">
            <div class="welcome-card" id="welcomeCard">
                <div class="welcome-hero">
                    <div class="welcome-icon" aria-hidden="true">
                        <svg class="lf-svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19h16" /><path d="M4 15l4-8h8l4 8" /><path d="M9 11h6" /></svg>
                    </div>
                    <div>
                        <h3>LocalForge-AI 3.0 · Autonomous Swarm</h3>
                        <div class="welcome-sub">Antigravity-style coding agent with parallel <code>/swarm</code> workers, isolated branches, and inline diff approvals.</div>
                    </div>
                </div>
                <div class="welcome-features">
                    <div><strong>/swarm:</strong> Parallel coordinator, workers, verifier &amp; SQLite board</div>
                    <div><strong>Multi-Provider:</strong> DeepSeek, Gemini, OpenAI, Anthropic, OpenRouter &amp; Ollama</div>
                    <div><strong>Safe Landing:</strong> Isolated worker edits reviewed with inline diffs</div>
                </div>
                <div>
                    <div class="welcome-prompts-label">Try asking or launching a swarm</div>
                    <div class="starter-chips">
                        <button type="button" class="starter-chip" data-prompt="/swarm Audit this codebase in parallel and add missing unit tests.">/swarm Audit &amp; test</button>
                        <button type="button" class="starter-chip" data-prompt="/plan Design and implement a new feature safely.">/plan Feature design</button>
                        <button type="button" class="starter-chip" data-prompt="Summarize this workspace architecture and entry points.">Summarize workspace</button>
                    </div>
                </div>
            </div>
        </div>

        <!-- ── SWARM OVERVIEW PANEL ── -->
        <div id="swarmView" class="panel-scroll" style="display:none;">
            <div class="swarm-summary-card">
                <div class="swarm-header-top">
                    <span id="swarmTitleEl" class="swarm-title">No active swarm</span>
                    <span id="swarmStatusBadge" class="state-badge waiting">idle</span>
                </div>
                <div class="progress-track"><div id="swarmProgressBar" class="progress-fill"></div></div>
                <div id="swarmGoalEl" class="swarm-goal">Run <code>/swarm &lt;goal&gt;</code> in the composer to spin up parallel workers, a verifier, and the shared message board.</div>
                <div id="swarmStepsBox"></div>
                <div class="swarm-toolbar">
                    <div class="swarm-toolbar-row">
                        <button id="refreshSwarmBtn" class="link-btn" type="button">↻ Sync Swarm</button>
                        <button id="stopSwarmBtn" class="btn-reject" style="flex:0;display:none;" type="button">Stop Swarm</button>
                    </div>
                    <div class="swarm-export-bar" id="swarmExportBar">
                        <button id="exportSwarmJsonBtn" class="export-btn swarm-export-btn" type="button" data-mode="single" data-format="json" title="Export swarm logs as single JSON file" disabled>&#11015; Logs (.json)</button>
                        <button id="exportSwarmMdBtn" class="export-btn swarm-export-btn" type="button" data-mode="single" data-format="markdown" title="Export swarm logs as single Markdown report" disabled>&#11015; Logs (.md)</button>
                        <button id="exportSwarmZipBtn" class="export-btn swarm-export-btn" type="button" data-mode="split" data-format="json" title="Export separate per-member &amp; board files as ZIP archive" disabled>&#11015; Split (.zip)</button>
                        <label class="export-filter-toggle" title="Filter out thinking blocks and routine successful read/search calls"><input id="exportImportantToggle" type="checkbox" /><span>Important Only</span></label>
                    </div>
                    <div id="swarmExportStatus" class="swarm-export-status" aria-live="polite"></div>
                </div>
            </div>
            <div id="swarmLogDrawer" class="log-drawer"></div>
            <div id="swarmRoster" style="display:flex;flex-direction:column;gap:8px;flex-shrink:0;"></div>
        </div>

        <!-- ── MESSAGE BOARD PANEL ── -->
        <div id="boardView" class="panel-scroll" style="display:none;">
            <div class="board-toolbar">
                <div class="board-filters" id="boardFilters">
                    <button type="button" class="board-filter-btn active" data-filter="all">All</button>
                    <button type="button" class="board-filter-btn" data-filter="done">[done]</button>
                    <button type="button" class="board-filter-btn" data-filter="workers">Workers</button>
                    <button type="button" class="board-filter-btn" data-filter="coordinator">Coordinator</button>
                </div>
                <div class="swarm-export-bar" id="boardExportBar">
                    <button id="exportBoardJsonBtn" class="export-btn swarm-export-btn" type="button" data-mode="single" data-format="json" title="Export swarm &amp; board logs as JSON" disabled>&#11015; .json</button>
                    <button id="exportBoardMdBtn" class="export-btn swarm-export-btn" type="button" data-mode="single" data-format="markdown" title="Export swarm &amp; board logs as Markdown" disabled>&#11015; .md</button>
                    <button id="exportBoardZipBtn" class="export-btn swarm-export-btn" type="button" data-mode="split" data-format="json" title="Export separate per-member &amp; board files as ZIP archive" disabled>&#11015; Split (.zip)</button>
                    <label class="export-filter-toggle" title="Filter out thinking blocks and routine successful read/search calls"><input id="exportBoardImportantToggle" type="checkbox" /><span>Important Only</span></label>
                </div>
            </div>
            <div id="boardFeed" style="display:flex;flex-direction:column;gap:8px;flex:1;overflow-y:auto;">
                <div class="swarm-goal">Board messages (#seq, @mentions, [done]) appear here live during a <code>/swarm</code> run.</div>
            </div>
            <div style="display:flex;gap:6px;padding-top:6px;border-top:1px solid var(--lf-border);">
                <input id="boardInput" class="cfg-input-text" type="text" placeholder="Post to board (e.g. @coordinator check status)..." />
                <button id="boardSendBtn" class="primary-btn" type="button">Post</button>
            </div>
        </div>

        <div id="approvalPanel" class="approval-panel"></div>

        <div id="contextWarningBanner" class="context-warning-banner" role="alert" aria-live="polite">
            <div class="context-warning-head">
                <span class="context-warning-title" id="contextWarningTitle">Context Window Warning</span>
                <span class="context-warning-stats" id="contextWarningStats"></span>
                <button type="button" id="dismissContextWarningBtn" class="context-warning-dismiss" title="Dismiss warning" aria-label="Dismiss context warning">&times;</button>
            </div>
            <div class="context-warning-msg" id="contextWarningMsg"></div>
            <div class="context-warning-actions">
                <button type="button" id="startNewConvBannerBtn" class="context-warning-new-btn">Start New Conversation</button>
            </div>
        </div>

        <div class="footer" id="mainFooter">
            <div id="slashMenu" class="slash-menu"></div>
            <div class="composer-box">
                <textarea id="promptInput" class="chat-input" rows="1" placeholder="Ask anything, or type / for /swarm, /plan, /new..."></textarea>
                <div class="composer-toolbar">
                    <div class="mode-toggle">
                        <button type="button" id="btnInsertSwarm" class="mode-btn active" title="Insert /swarm command">/swarm</button>
                        <button type="button" id="btnInsertPlan" class="mode-btn" title="Insert /plan command">/plan</button>
                        <div class="approval-seg" id="composerApprovalSeg" title="Execution approval mode (Antigravity-style)">
                            <button type="button" class="ap-btn" data-mode="manual" title="Manual (Request Review): Confirm every file edit and command">Manual</button>
                            <button type="button" class="ap-btn active" data-mode="auto" title="Auto (Agent Decides): Safe workspace edits & checks auto-run; risky ops ask">Auto</button>
                            <button type="button" class="ap-btn" data-mode="turbo" title="Turbo (Always Proceed): Full autonomy inside workspace without prompts">Turbo</button>
                        </div>
                    </div>
                    <button id="actionBtn" class="primary-btn">
                        <svg class="lf-svg" width="12" height="12" viewBox="0 0 16 16" fill="currentColor"><path d="M1.5 2.2l13 5.8-13 5.8 1.8-4.7 6.7-1.1-6.7-1.1L1.5 2.2z" /></svg>
                        <span>Send</span>
                    </button>
                </div>
            </div>
            <div class="action-row">
                <span class="composer-hint">Type / for commands · Enter to send</span>
                <button id="clearMemoryBtn" class="link-btn" title="Clear persisted SQLite memory">Clear Memory</button>
            </div>
        </div>
    </div>

    <!-- ── SETTINGS VIEW ── -->
    <div id="settingsView" class="view-container">
        <div class="settings-nav-bar">
            <button id="btnBackToChat" class="btn-back-chat">
                <svg class="lf-svg" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M10 3L5 8l5 5" /></svg>
                <span>Back to Chat</span>
            </button>
            <span class="settings-page-title">LocalForge 3.0 Config</span>
        </div>

        <div class="settings-scroll-container" id="settingsScrollContainer">
            <!-- CARD 1: CLOUD API PROVIDERS & KEYS -->
            <div class="cfg-card">
                <div class="cfg-card-header"><span>Cloud LLM Providers &amp; API Keys</span></div>
                <div class="cfg-card-body">
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_activeProvider">Primary Provider</label>
                        <select id="set_activeProvider" class="cfg-input-text">
                            <option value="deepseek">DeepSeek API (deepseek-chat / deepseek-reasoner)</option>
                            <option value="gemini">Google Gemini API</option>
                            <option value="openai">OpenAI API</option>
                            <option value="anthropic">Anthropic Claude API</option>
                            <option value="openrouter">OpenRouter API</option>
                            <option value="ollama">Ollama (Local)</option>
                        </select>
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_deepseekApiKey">DeepSeek API Key <span id="badge_key_deepseek" class="badge-tag adv">Not set</span></label>
                        <input type="password" id="set_deepseekApiKey" class="cfg-input-text" placeholder="sk-... (stored in VS Code SecretStorage)">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_geminiApiKey">Gemini API Key <span id="badge_key_gemini" class="badge-tag adv">Not set</span></label>
                        <input type="password" id="set_geminiApiKey" class="cfg-input-text" placeholder="AIza...">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_openaiApiKey">OpenAI API Key <span id="badge_key_openai" class="badge-tag adv">Not set</span></label>
                        <input type="password" id="set_openaiApiKey" class="cfg-input-text" placeholder="sk-...">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_anthropicApiKey">Anthropic API Key <span id="badge_key_anthropic" class="badge-tag adv">Not set</span></label>
                        <input type="password" id="set_anthropicApiKey" class="cfg-input-text" placeholder="sk-ant-...">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_openrouterApiKey">OpenRouter API Key <span id="badge_key_openrouter" class="badge-tag adv">Not set</span></label>
                        <input type="password" id="set_openrouterApiKey" class="cfg-input-text" placeholder="sk-or-...">
                    </div>
                </div>
            </div>

            <!-- CARD 2: SWARM & MODEL ROLES -->
            <div class="cfg-card">
                <div class="cfg-card-header"><span>Swarm &amp; Per-Agent Models</span></div>
                <div class="cfg-card-body">
                    <div class="cfg-item">
                        <div class="cfg-label">Quick DeepSeek Presets</div>
                        <div class="cfg-help">Populate models &amp; KV-cache optimal routing in one click, then click Save &amp; Apply.</div>
                        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:2px;">
                            <button type="button" class="mode-btn" id="presetDeepseekV3">Fast V3</button>
                            <button type="button" class="mode-btn" id="presetDeepseekR1">Deep R1</button>
                            <button type="button" class="mode-btn" id="presetHybridSwarm">Hybrid Swarm (R1 + V3)</button>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_defaultModel">Default Model</label>
                        <input type="text" id="set_defaultModel" class="cfg-input-text" placeholder="deepseek-chat">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_coordinatorModel">Coordinator Model Override</label>
                        <div class="cfg-help">Optional (e.g. deepseek-reasoner, gemini:gemini-2.5-pro). Blank = Default Model.</div>
                        <input type="text" id="set_coordinatorModel" class="cfg-input-text" placeholder="Inherit default">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_workerModel">Worker Model Override</label>
                        <input type="text" id="set_workerModel" class="cfg-input-text" placeholder="Inherit default">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_verifierModel">Verifier Model Override</label>
                        <input type="text" id="set_verifierModel" class="cfg-input-text" placeholder="Inherit default">
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_swarmMaxWorkers">Parallel Swarm Workers</label>
                            <span class="badge-tag rec" id="swarm_workers_badge">4 workers</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_swarmMaxWorkers_slider" min="1" max="12" step="1" value="4">
                            <input type="number" id="set_swarmMaxWorkers" min="1" max="12" value="4">
                            <span class="range-unit">wrk</span>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_swarmWorkspaceMode">Worker Workspace Isolation</label>
                        <select id="set_swarmWorkspaceMode" class="cfg-input-text">
                            <option value="branch">branch (Isolated git worktree / snapshot copy)</option>
                            <option value="share">share (Isolated directory copy)</option>
                            <option value="inherit">inherit (Shared workspace root)</option>
                        </select>
                    </div>
                </div>
            </div>

            <!-- CARD 3: AGENT LOOP CONTROL -->
            <div class="cfg-card">
                <div class="cfg-card-header"><span>Agent Loop &amp; Approvals</span></div>
                <div class="cfg-card-body">
                    <div class="cfg-item-inline">
                        <div>
                            <div class="cfg-label">Streaming Responses</div>
                            <div class="cfg-help">Stream tokens &amp; thinking live</div>
                        </div>
                        <label class="switch"><input type="checkbox" id="set_streamingEnabled" checked><span class="slider-round"></span></label>
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_maxIterations">Max Iterations</label>
                            <span class="badge-tag rec" id="iter_badge">16 cycles</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_maxIterations_slider" min="4" max="64" step="1" value="16">
                            <input type="number" id="set_maxIterations" min="4" max="64" value="16">
                            <span class="range-unit">steps</span>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_maxRepairAttempts">Max Self-Repair Attempts</label>
                            <span class="badge-tag rec" id="repair_badge">4 attempts</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_maxRepairAttempts_slider" min="1" max="10" step="1" value="4">
                            <input type="number" id="set_maxRepairAttempts" min="1" max="10" value="4">
                            <span class="range-unit">runs</span>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_approvalMode">Execution &amp; Approval Policy <span class="badge-tag rec">Antigravity</span></label>
                        <select id="set_approvalMode" class="cfg-input-text">
                            <option value="manual">Manual — Request Review before edits &amp; commands</option>
                            <option value="auto">Auto — Agent Decides (safe edits/tests auto-run; deletions/conflicts/installs ask)</option>
                            <option value="turbo">Turbo — Always Proceed autonomously inside workspace</option>
                        </select>
                        <div class="cfg-help">Controls file writes, swarm landing, tests, and command approvals. You can also switch live from the composer.</div>
                    </div>
                </div>
            </div>

            <!-- CARD 4: BACKEND, CONTEXT & OLLAMA FALLBACK -->
            <div class="cfg-card">
                <div class="cfg-card-header"><span>Backend, Context &amp; Ollama Fallback</span></div>
                <div class="cfg-card-body">
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_backendUrl">FastAPI Backend URL</label>
                        <input type="text" id="set_backendUrl" class="cfg-input-text" placeholder="http://127.0.0.1:8765">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_ollamaUrl">Ollama Server URL</label>
                        <input type="text" id="set_ollamaUrl" class="cfg-input-text" placeholder="http://127.0.0.1:11434">
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_contextWindow">Context Window (Ollama)</label>
                            <span class="badge-tag rec" id="ctx_badge">4096 tokens</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_contextWindow_slider" min="512" max="16384" step="512" value="4096">
                            <input type="number" id="set_contextWindow" min="512" max="32768" step="512" value="4096">
                            <span class="range-unit">tok</span>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_maxObservationChars">Max Observation Chars</label>
                            <span class="badge-tag rec" id="obs_badge">3600 chars</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_maxObservationChars_slider" min="500" max="16000" step="100" value="3600">
                            <input type="number" id="set_maxObservationChars" min="500" max="16000" step="100" value="3600">
                            <span class="range-unit">chr</span>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_requestTimeout">Request Timeout</label>
                            <span class="badge-tag rec" id="timeout_badge">300 sec</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_requestTimeout_slider" min="10" max="600" step="10" value="300">
                            <input type="number" id="set_requestTimeout" min="10" max="600" step="10" value="300">
                            <span class="range-unit">sec</span>
                        </div>
                    </div>
                    <div class="cfg-item">
                        <div class="cfg-item-inline">
                            <label class="cfg-label" for="set_numPredict">Max Reply Tokens</label>
                            <span class="badge-tag rec" id="np_badge">1024 tok</span>
                        </div>
                        <div class="range-box">
                            <input type="range" id="set_numPredict_slider" min="128" max="4096" step="64" value="1024">
                            <input type="number" id="set_numPredict" min="64" max="8192" step="64" value="1024">
                            <span class="range-unit">tok</span>
                        </div>
                    </div>
                    <div class="cfg-item-inline">
                        <div>
                            <div class="cfg-label">Disable Local Thinking</div>
                            <div class="cfg-help">think=false for local Ollama qwen3/R1</div>
                        </div>
                        <label class="switch"><input type="checkbox" id="set_disableThinking" checked><span class="slider-round"></span></label>
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_keepAlive">Ollama Keep-Alive</label>
                        <input type="text" id="set_keepAlive" class="cfg-input-text" placeholder="30m">
                    </div>
                    <div class="cfg-item">
                        <label class="cfg-label" for="set_numThread">Ollama CPU Threads</label>
                        <input type="number" id="set_numThread" min="0" max="64" step="1" value="0" class="cfg-input-text">
                    </div>
                </div>
            </div>
        </div>

        <div class="settings-bottom-bar">
            <div class="settings-btn-row">
                <button class="btn-save-cfg" id="btnSaveSettings">&#10003; Save &amp; Apply</button>
                <button class="btn-reset-cfg" id="btnResetSettings">&#8634; Reset</button>
            </div>
            <div class="cfg-feedback" id="settingsFeedback"></div>
        </div>
    </div>

    <script>
        const vscode = acquireVsCodeApi();

        window.onerror = function(msg, url, line) {
            vscode.postMessage({ type: 'clientError', message: String(msg) + ' (line ' + line + ')' });
        };
        window.onunhandledrejection = function(e) {
            vscode.postMessage({ type: 'clientError', message: 'Unhandled Promise: ' + String(e.reason) });
        };

        const statusPill = document.getElementById('statusPill');
        const statusText = document.getElementById('statusText');
        const providerSelector = document.getElementById('providerSelector');
        const modelSelector = document.getElementById('modelSelector');
        const refreshBtn = document.getElementById('refreshBtn');
        const diagnosticsBanner = document.getElementById('diagnosticsBanner');
        const activityBar = document.getElementById('activityBar');
        const activityPhase = document.getElementById('activityPhase');
        const activityMsg = document.getElementById('activityMsg');
        const workspaceBadge = document.getElementById('workspaceBadge');
        const contextIndicator = document.getElementById('contextIndicator');
        const usageBadge = document.getElementById('usageBadge');

        const tabChat = document.getElementById('tabChat');
        const tabSwarm = document.getElementById('tabSwarm');
        const tabBoard = document.getElementById('tabBoard');
        const swarmCountBadge = document.getElementById('swarmCountBadge');
        const boardCountBadge = document.getElementById('boardCountBadge');

        const chatView = document.getElementById('chatView');
        const chatContainer = document.getElementById('chatContainer');
        const swarmView = document.getElementById('swarmView');
        const boardView = document.getElementById('boardView');
        const settingsView = document.getElementById('settingsView');
        const settingsNavBtn = document.getElementById('settingsNavBtn');
        const btnBackToChat = document.getElementById('btnBackToChat');

        const welcomeCard = document.getElementById('welcomeCard');
        const approvalPanel = document.getElementById('approvalPanel');
        const contextWarningBanner = document.getElementById('contextWarningBanner');
        const contextWarningTitle = document.getElementById('contextWarningTitle');
        const contextWarningStats = document.getElementById('contextWarningStats');
        const contextWarningMsg = document.getElementById('contextWarningMsg');
        const dismissContextWarningBtn = document.getElementById('dismissContextWarningBtn');
        const startNewConvBannerBtn = document.getElementById('startNewConvBannerBtn');
        const promptInput = document.getElementById('promptInput');
        const slashMenu = document.getElementById('slashMenu');
        const actionBtn = document.getElementById('actionBtn');
        const newChatBtn = document.getElementById('newChatBtn');
        const clearMemoryBtn = document.getElementById('clearMemoryBtn');
        const btnInsertSwarm = document.getElementById('btnInsertSwarm');
        const btnInsertPlan = document.getElementById('btnInsertPlan');

        const swarmTitleEl = document.getElementById('swarmTitleEl');
        const swarmGoalEl = document.getElementById('swarmGoalEl');
        const swarmStatusBadge = document.getElementById('swarmStatusBadge');
        const swarmProgressBar = document.getElementById('swarmProgressBar');
        const swarmStepsBox = document.getElementById('swarmStepsBox');
        const swarmRoster = document.getElementById('swarmRoster');
        const swarmLogDrawer = document.getElementById('swarmLogDrawer');
        const stopSwarmBtn = document.getElementById('stopSwarmBtn');
        const refreshSwarmBtn = document.getElementById('refreshSwarmBtn');
        const exportSwarmJsonBtn = document.getElementById('exportSwarmJsonBtn');
        const exportSwarmMdBtn = document.getElementById('exportSwarmMdBtn');
        const exportSwarmZipBtn = document.getElementById('exportSwarmZipBtn');
        const exportBoardJsonBtn = document.getElementById('exportBoardJsonBtn');
        const exportBoardMdBtn = document.getElementById('exportBoardMdBtn');
        const exportBoardZipBtn = document.getElementById('exportBoardZipBtn');
        const exportImportantToggle = document.getElementById('exportImportantToggle');
        const exportBoardImportantToggle = document.getElementById('exportBoardImportantToggle');
        const swarmExportStatus = document.getElementById('swarmExportStatus');
        const boardFeed = document.getElementById('boardFeed');
        const boardInput = document.getElementById('boardInput');
        const boardSendBtn = document.getElementById('boardSendBtn');
        const boardFilters = document.getElementById('boardFilters');

        // Settings Elements
        const set_backendUrl = document.getElementById('set_backendUrl');
        const set_activeProvider = document.getElementById('set_activeProvider');
        const set_deepseekApiKey = document.getElementById('set_deepseekApiKey');
        const set_geminiApiKey = document.getElementById('set_geminiApiKey');
        const set_openaiApiKey = document.getElementById('set_openaiApiKey');
        const set_anthropicApiKey = document.getElementById('set_anthropicApiKey');
        const set_openrouterApiKey = document.getElementById('set_openrouterApiKey');
        const set_ollamaUrl = document.getElementById('set_ollamaUrl');
        const set_defaultModel = document.getElementById('set_defaultModel');
        const set_coordinatorModel = document.getElementById('set_coordinatorModel');
        const set_workerModel = document.getElementById('set_workerModel');
        const set_verifierModel = document.getElementById('set_verifierModel');
        const set_swarmMaxWorkers = document.getElementById('set_swarmMaxWorkers');
        const set_swarmMaxWorkers_slider = document.getElementById('set_swarmMaxWorkers_slider');
        const swarm_workers_badge = document.getElementById('swarm_workers_badge');
        const set_swarmWorkspaceMode = document.getElementById('set_swarmWorkspaceMode');
        const set_streamingEnabled = document.getElementById('set_streamingEnabled');
        const set_maxIterations = document.getElementById('set_maxIterations');
        const set_maxIterations_slider = document.getElementById('set_maxIterations_slider');
        const iter_badge = document.getElementById('iter_badge');
        const set_maxRepairAttempts = document.getElementById('set_maxRepairAttempts');
        const set_maxRepairAttempts_slider = document.getElementById('set_maxRepairAttempts_slider');
        const repair_badge = document.getElementById('repair_badge');
        const set_approvalMode = document.getElementById('set_approvalMode');
        const composerApprovalSeg = document.getElementById('composerApprovalSeg');
        const set_contextWindow = document.getElementById('set_contextWindow');
        const set_contextWindow_slider = document.getElementById('set_contextWindow_slider');
        const ctx_badge = document.getElementById('ctx_badge');
        const set_maxObservationChars = document.getElementById('set_maxObservationChars');
        const set_maxObservationChars_slider = document.getElementById('set_maxObservationChars_slider');
        const obs_badge = document.getElementById('obs_badge');
        const set_requestTimeout = document.getElementById('set_requestTimeout');
        const set_requestTimeout_slider = document.getElementById('set_requestTimeout_slider');
        const timeout_badge = document.getElementById('timeout_badge');
        const set_numPredict = document.getElementById('set_numPredict');
        const set_numPredict_slider = document.getElementById('set_numPredict_slider');
        const np_badge = document.getElementById('np_badge');
        const set_disableThinking = document.getElementById('set_disableThinking');
        const set_keepAlive = document.getElementById('set_keepAlive');
        const set_numThread = document.getElementById('set_numThread');
        const btnSaveSettings = document.getElementById('btnSaveSettings');
        const btnResetSettings = document.getElementById('btnResetSettings');
        const settingsFeedback = document.getElementById('settingsFeedback');

        const SVG_SEND = '<svg class="lf-svg" width="12" height="12" viewBox="0 0 16 16" fill="currentColor"><path d="M1.5 2.2l13 5.8-13 5.8 1.8-4.7 6.7-1.1-6.7-1.1L1.5 2.2z" /></svg>';
        const SVG_STOP = '<svg class="lf-svg" width="11" height="11" viewBox="0 0 16 16" fill="currentColor"><rect x="3" y="3" width="10" height="10" rx="1.5" /></svg>';
        const SVG_COPY = '<svg class="lf-svg" width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><rect x="5" y="5" width="8.5" height="8.5" rx="1.2"/><path d="M11 3H3.5A1.5 1.5 0 0 0 2 4.5V11"/></svg>';
        const SVG_CHECK = '<svg class="lf-svg" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8.5l3.2 3.2L13 4.8"/></svg>';
        const SVG_CROSS = '<svg class="lf-svg" width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 4l8 8M12 4l-8 8"/></svg>';
        const SVG_CHEVRON = '<svg class="lf-svg" width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 6l4 4 4-4" /></svg>';

        const SLASH_COMMANDS = [
            { cmd: '/swarm ', desc: 'Launch parallel coordinator + workers + verifier' },
            { cmd: '/plan ', desc: 'Structured plan + ReAct execution' },
            { cmd: '/new', desc: 'Start a fresh conversation' },
            { cmd: '/status', desc: 'Refresh provider & workspace status' }
        ];

        let isGenerating = false;
        let currentAssistantBubble = null;
        let currentAssistantStream = null;
        let currentAssistantRow = null;
        let currentAssistantText = '';
        let currentSwarmInlineCard = null;
        let isSettingsOpen = false;
        let activeTab = 'chat';
        let toolCallSeq = 0;
        let slashSelectedIdx = 0;
        let activeSwarmId = null;
        let activeSwarmTitle = '';
        let activeSwarmStatus = 'idle';
        let currentSteps = [];
        let swarmMembersMap = {};
        let boardMessagesList = [];
        let boardFilter = 'all';
        let activeLogMember = null;
        let activeContextProvider = 'deepseek';
        let activeContextModel = 'deepseek-chat';
        let configuredContextWindow = 4096;
        let dismissedContextLevel = null;
        let lastContextWarningLevel = null;
        let hasExplicitContextWarning = false;

        const CLIENT_MODEL_CONTEXT_WINDOWS = {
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
            'openai/gpt-4.1-mini': 1047576
        };

        function getClientContextWindow(provider, model) {
            const rawModel = String(model || '').trim();
            const prov = String(provider || '').trim().toLowerCase();
            const cleanModel = (rawModel.indexOf(':') !== -1 && prov !== 'ollama')
                ? rawModel.slice(rawModel.indexOf(':') + 1).trim()
                : rawModel;
            if (cleanModel && CLIENT_MODEL_CONTEXT_WINDOWS[cleanModel] !== undefined) {
                return CLIENT_MODEL_CONTEXT_WINDOWS[cleanModel];
            }
            if (rawModel && CLIENT_MODEL_CONTEXT_WINDOWS[rawModel] !== undefined) {
                return CLIENT_MODEL_CONTEXT_WINDOWS[rawModel];
            }
            if (prov === 'ollama' || (!prov && rawModel.indexOf(':') !== -1)) {
                return configuredContextWindow || 4096;
            }
            if (prov === 'deepseek' || cleanModel.toLowerCase().indexOf('deepseek-') === 0) {
                return 1000000;
            }
            if (prov === 'gemini' || cleanModel.toLowerCase().indexOf('gemini-') === 0) {
                return 1048576;
            }
            return 1000000;
        }

        function setContextIndicator(inputTokens, contextWindow, usagePct, level) {
            if (!contextIndicator) return;
            const pct = Number.isFinite(usagePct) ? usagePct : 0;
            const clampedPct = Math.max(0, Math.min(100, pct));
            const normLevel = level || (pct >= 90 ? 'critical' : (pct >= 75 ? 'warning' : ''));
            contextIndicator.style.display = 'inline-flex';
            contextIndicator.innerText = 'Ctx ' + clampedPct + '%';
            contextIndicator.className = 'usage-pill context-pill' + (normLevel ? ' ' + normLevel : '');
            contextIndicator.title = 'Context: ' + Number(inputTokens || 0).toLocaleString() + ' / ' + Number(contextWindow || 0).toLocaleString() + ' tokens (' + pct + '%)';
        }

        function showContextWarning(warning) {
            if (!warning) return;
            const level = warning.level === 'critical' ? 'critical' : 'warning';
            const inputTokens = Number(warning.input_tokens || 0);
            const ctxWindow = Number(warning.context_window || getClientContextWindow(activeContextProvider, warning.model || activeContextModel));
            const usagePct = warning.usage_pct !== undefined
                ? Number(warning.usage_pct)
                : (ctxWindow > 0 ? Math.round((inputTokens / ctxWindow) * 1000) / 10 : 0);

            setContextIndicator(inputTokens, ctxWindow, usagePct, level);
            lastContextWarningLevel = level;

            if (dismissedContextLevel === 'critical' || (dismissedContextLevel === 'warning' && level === 'warning')) {
                return;
            }
            if (!contextWarningBanner) return;

            contextWarningBanner.className = 'context-warning-banner active ' + level;
            if (contextWarningTitle) {
                contextWarningTitle.innerText = level === 'critical' ? 'Context Window Critical' : 'Context Window Warning';
            }
            if (contextWarningStats) {
                contextWarningStats.innerText = usagePct + '% · ' + inputTokens.toLocaleString() + ' / ' + ctxWindow.toLocaleString() + ' tok';
            }
            if (contextWarningMsg) {
                contextWarningMsg.innerText = warning.message || ('Context window ' + usagePct + '% full — start a new conversation to avoid truncation or loops.');
            }
        }

        function clearContextWarning() {
            dismissedContextLevel = null;
            lastContextWarningLevel = null;
            hasExplicitContextWarning = false;
            if (contextWarningBanner) {
                contextWarningBanner.className = 'context-warning-banner';
            }
            if (contextWarningStats) contextWarningStats.innerText = '';
            if (contextWarningMsg) contextWarningMsg.innerText = '';
            if (contextIndicator) {
                contextIndicator.style.display = 'none';
                contextIndicator.innerText = 'Ctx 0%';
                contextIndicator.className = 'usage-pill context-pill';
                contextIndicator.title = 'Estimated context window usage';
            }
        }

        function updateContextIndicatorFromUsage(usage, contextWindowOverride, modelName, isSingleTurn) {
            if (!usage || !usage.input_tokens || usage.input_tokens <= 0) return;
            if (hasExplicitContextWarning) return;
            const mod = modelName || activeContextModel;
            const ctxWin = Number(contextWindowOverride || usage.context_window || getClientContextWindow(activeContextProvider, mod));
            if (ctxWin <= 0) return;
            const pct = Math.round((usage.input_tokens / ctxWin) * 1000) / 10;
            const level = pct >= 90 ? 'critical' : (pct >= 75 ? 'warning' : '');
            setContextIndicator(usage.input_tokens, ctxWin, pct, level);
            if ((isSingleTurn || usage.context_window) && pct >= 75) {
                showContextWarning({
                    level: level,
                    input_tokens: usage.input_tokens,
                    context_window: ctxWin,
                    usage_pct: pct,
                    model: mod,
                    source: isSingleTurn ? 'chat' : 'agent',
                    message: 'Context window ' + pct + '% full (' + Number(usage.input_tokens).toLocaleString() + ' / ' + ctxWin.toLocaleString() + ' tokens) — start a new conversation to avoid truncation or loops.'
                });
            }
        }

        function scrollChatSmart() {
            if (!chatContainer) return;
            const dist = chatContainer.scrollHeight - chatContainer.scrollTop - chatContainer.clientHeight;
            if (dist < 140) {
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
        }

        function switchTab(tab) {
            activeTab = tab;
            tabChat.classList.toggle('active', tab === 'chat');
            tabSwarm.classList.toggle('active', tab === 'swarm');
            tabBoard.classList.toggle('active', tab === 'board');
            chatContainer.style.display = tab === 'chat' ? 'flex' : 'none';
            swarmView.style.display = tab === 'swarm' ? 'flex' : 'none';
            boardView.style.display = tab === 'board' ? 'flex' : 'none';
        }
        window.switchTab = switchTab;
        tabChat.addEventListener('click', () => switchTab('chat'));
        tabSwarm.addEventListener('click', () => switchTab('swarm'));
        tabBoard.addEventListener('click', () => switchTab('board'));

        function switchView(showSettings) {
            isSettingsOpen = showSettings;
            if (isSettingsOpen) {
                chatView.style.display = 'none';
                settingsView.classList.add('active');
                settingsNavBtn.classList.add('active');
                vscode.postMessage({ type: 'loadSettings' });
            } else {
                settingsView.classList.remove('active');
                chatView.style.display = 'flex';
                settingsNavBtn.classList.remove('active');
            }
        }
        settingsNavBtn.addEventListener('click', () => switchView(!isSettingsOpen));
        btnBackToChat.addEventListener('click', () => switchView(false));

        function bindRange(slider, numberInput, badge, suffix) {
            if (!slider || !numberInput) return;
            slider.addEventListener('input', () => {
                numberInput.value = slider.value;
                if (badge) badge.innerText = slider.value + ' ' + suffix;
            });
            numberInput.addEventListener('input', () => {
                slider.value = numberInput.value;
                if (badge) badge.innerText = numberInput.value + ' ' + suffix;
            });
        }
        bindRange(set_swarmMaxWorkers_slider, set_swarmMaxWorkers, swarm_workers_badge, 'workers');
        bindRange(set_maxIterations_slider, set_maxIterations, iter_badge, 'cycles');
        bindRange(set_maxRepairAttempts_slider, set_maxRepairAttempts, repair_badge, 'attempts');
        bindRange(set_contextWindow_slider, set_contextWindow, ctx_badge, 'tokens');
        bindRange(set_maxObservationChars_slider, set_maxObservationChars, obs_badge, 'chars');
        bindRange(set_requestTimeout_slider, set_requestTimeout, timeout_badge, 'sec');
        bindRange(set_numPredict_slider, set_numPredict, np_badge, 'tok');

        function syncApprovalModeUi(mode) {
            const norm = (mode === 'manual' || mode === 'turbo') ? mode : 'auto';
            if (set_approvalMode) set_approvalMode.value = norm;
            if (composerApprovalSeg) {
                composerApprovalSeg.querySelectorAll('.ap-btn').forEach(btn => {
                    btn.classList.toggle('active', btn.getAttribute('data-mode') === norm);
                });
            }
        }
        if (composerApprovalSeg) {
            composerApprovalSeg.querySelectorAll('.ap-btn').forEach(btn => {
                btn.addEventListener('click', () => {
                    const mode = btn.getAttribute('data-mode') || 'auto';
                    syncApprovalModeUi(mode);
                    vscode.postMessage({ type: 'setApprovalMode', approvalMode: mode });
                });
            });
        }

        if (btnSaveSettings) {
            btnSaveSettings.addEventListener('click', () => {
                const chosenApprovalMode = set_approvalMode ? set_approvalMode.value : 'auto';
                syncApprovalModeUi(chosenApprovalMode);
                const newSettings = {
                    backendUrl: set_backendUrl ? set_backendUrl.value.trim() : undefined,
                    activeProvider: set_activeProvider ? set_activeProvider.value : undefined,
                    deepseekApiKey: set_deepseekApiKey ? set_deepseekApiKey.value.trim() : '',
                    geminiApiKey: set_geminiApiKey ? set_geminiApiKey.value.trim() : '',
                    openaiApiKey: set_openaiApiKey ? set_openaiApiKey.value.trim() : '',
                    anthropicApiKey: set_anthropicApiKey ? set_anthropicApiKey.value.trim() : '',
                    openrouterApiKey: set_openrouterApiKey ? set_openrouterApiKey.value.trim() : '',
                    ollamaUrl: set_ollamaUrl ? set_ollamaUrl.value.trim() : undefined,
                    defaultModel: set_defaultModel ? set_defaultModel.value.trim() : undefined,
                    coordinatorModel: set_coordinatorModel ? set_coordinatorModel.value.trim() : '',
                    workerModel: set_workerModel ? set_workerModel.value.trim() : '',
                    verifierModel: set_verifierModel ? set_verifierModel.value.trim() : '',
                    swarmMaxConcurrentWorkers: set_swarmMaxWorkers ? parseInt(set_swarmMaxWorkers.value, 10) : 4,
                    swarmDefaultWorkspaceMode: set_swarmWorkspaceMode ? set_swarmWorkspaceMode.value : 'branch',
                    streamingEnabled: set_streamingEnabled ? set_streamingEnabled.checked : true,
                    maxIterations: set_maxIterations ? parseInt(set_maxIterations.value, 10) : 16,
                    maxRepairAttempts: set_maxRepairAttempts ? parseInt(set_maxRepairAttempts.value, 10) : 4,
                    approvalMode: chosenApprovalMode,
                    autoApprove: chosenApprovalMode === 'turbo',
                    contextWindow: set_contextWindow ? parseInt(set_contextWindow.value, 10) : 4096,
                    maxObservationChars: set_maxObservationChars ? parseInt(set_maxObservationChars.value, 10) : 3600,
                    requestTimeout: set_requestTimeout ? parseInt(set_requestTimeout.value, 10) : 300,
                    numPredict: set_numPredict ? parseInt(set_numPredict.value, 10) : 1024,
                    disableThinking: set_disableThinking ? set_disableThinking.checked : true,
                    keepAlive: set_keepAlive ? set_keepAlive.value.trim() : '30m',
                    numThread: set_numThread ? parseInt(set_numThread.value, 10) : 0,
                };
                vscode.postMessage({ type: 'saveSettings', settings: newSettings });
                if (set_deepseekApiKey) set_deepseekApiKey.value = '';
                if (set_geminiApiKey) set_geminiApiKey.value = '';
                if (set_openaiApiKey) set_openaiApiKey.value = '';
                if (set_anthropicApiKey) set_anthropicApiKey.value = '';
                if (set_openrouterApiKey) set_openrouterApiKey.value = '';
                if (settingsFeedback) {
                    settingsFeedback.innerText = '✓ Settings saved and applied!';
                    setTimeout(() => { if (settingsFeedback) settingsFeedback.innerText = ''; }, 3000);
                }
            });
        }
        if (btnResetSettings) {
            btnResetSettings.addEventListener('click', () => {
                vscode.postMessage({ type: 'resetSettings' });
            });
        }

        function applyModelPreset(label, cfg) {
            if (set_activeProvider) set_activeProvider.value = cfg.activeProvider;
            if (set_defaultModel) set_defaultModel.value = cfg.defaultModel;
            if (set_coordinatorModel) set_coordinatorModel.value = cfg.coordinatorModel;
            if (set_workerModel) set_workerModel.value = cfg.workerModel;
            if (set_verifierModel) set_verifierModel.value = cfg.verifierModel;
            if (settingsFeedback) {
                settingsFeedback.innerText = 'Preset loaded (' + label + ') — click Save & Apply to persist.';
            }
        }
        const presetDeepseekV3 = document.getElementById('presetDeepseekV3');
        const presetDeepseekR1 = document.getElementById('presetDeepseekR1');
        const presetHybridSwarm = document.getElementById('presetHybridSwarm');
        if (presetDeepseekV3) presetDeepseekV3.addEventListener('click', () => applyModelPreset('Fast V3', { activeProvider: 'deepseek', defaultModel: 'deepseek-chat', coordinatorModel: '', workerModel: '', verifierModel: '' }));
        if (presetDeepseekR1) presetDeepseekR1.addEventListener('click', () => applyModelPreset('Deep R1', { activeProvider: 'deepseek', defaultModel: 'deepseek-reasoner', coordinatorModel: '', workerModel: '', verifierModel: '' }));
        if (presetHybridSwarm) presetHybridSwarm.addEventListener('click', () => applyModelPreset('Hybrid Swarm', { activeProvider: 'deepseek', defaultModel: 'deepseek-chat', coordinatorModel: 'deepseek-reasoner', workerModel: 'deepseek-chat', verifierModel: 'deepseek-reasoner' }));

        function formatUsageSummary(u) {
            if (!u) return '0 tok · $0.0000';
            const total = u.total_tokens || 0;
            const cost = Number(u.cost_usd || 0).toFixed(4);
            const hitRate = Number(u.cache_hit_rate || 0);
            const hitPct = hitRate > 0 ? ' · ' + Math.round(hitRate * 100) + '% cache' : '';
            return total + ' tok · $' + cost + hitPct;
        }

        function formatUsageTooltip(u) {
            if (!u) return 'Session & Swarm Usage';
            return 'In: ' + (u.input_tokens || 0) + ' | Out: ' + (u.output_tokens || 0) +
                (u.cache_hit_tokens ? ' | Cache Hit: ' + u.cache_hit_tokens : '') +
                (u.reasoning_tokens ? ' | Reasoning: ' + u.reasoning_tokens : '') +
                ' | Est: $' + Number(u.cost_usd || 0).toFixed(4);
        }

        function escapeHtml(unsafe) {
            if (unsafe === undefined || unsafe === null) return '';
            return String(unsafe)
                .split('&').join('&amp;').split('<').join('&lt;').split('>').join('&gt;')
                .split('"').join('&quot;').split("'").join('&#039;');
        }

        function autoResizePrompt() {
            if (!promptInput) return;
            promptInput.style.height = 'auto';
            promptInput.style.height = Math.min(Math.max(promptInput.scrollHeight, 38), 140) + 'px';
        }

        function updateSlashMenu() {
            const val = promptInput.value;
            if (!val.startsWith('/') || val.indexOf(' ') !== -1) {
                slashMenu.classList.remove('active');
                return;
            }
            const query = val.toLowerCase();
            const matches = SLASH_COMMANDS.filter(c => c.cmd.trim().startsWith(query));
            if (matches.length === 0) {
                slashMenu.classList.remove('active');
                return;
            }
            slashSelectedIdx = Math.min(slashSelectedIdx, matches.length - 1);
            slashMenu.innerHTML = matches.map((c, idx) =>
                '<div class="slash-item' + (idx === slashSelectedIdx ? ' selected' : '') + '" data-cmd="' + escapeHtml(c.cmd) + '">' +
                    '<span class="slash-cmd">' + escapeHtml(c.cmd.trim()) + '</span>' +
                    '<span class="slash-desc">' + escapeHtml(c.desc) + '</span>' +
                '</div>'
            ).join('');
            slashMenu.classList.add('active');
            slashMenu.querySelectorAll('.slash-item').forEach(el => {
                el.addEventListener('click', () => {
                    promptInput.value = el.getAttribute('data-cmd') || '';
                    slashMenu.classList.remove('active');
                    autoResizePrompt();
                    promptInput.focus();
                });
            });
        }

        promptInput.addEventListener('input', () => {
            autoResizePrompt();
            updateSlashMenu();
        });

        document.querySelectorAll('.starter-chip').forEach((chip) => {
            chip.addEventListener('click', () => {
                const p = chip.getAttribute('data-prompt') || '';
                if (p) {
                    promptInput.value = p;
                    autoResizePrompt();
                    promptInput.focus();
                }
            });
        });

        if (btnInsertSwarm) {
            btnInsertSwarm.addEventListener('click', () => {
                if (!promptInput.value.startsWith('/swarm')) {
                    promptInput.value = '/swarm ' + promptInput.value.replace(/^\\/[a-z]+\\s*/i, '');
                }
                autoResizePrompt();
                promptInput.focus();
            });
        }
        if (btnInsertPlan) {
            btnInsertPlan.addEventListener('click', () => {
                if (!promptInput.value.startsWith('/plan')) {
                    promptInput.value = '/plan ' + promptInput.value.replace(/^\\/[a-z]+\\s*/i, '');
                }
                autoResizePrompt();
                promptInput.focus();
            });
        }

        function setGeneratingState(generating) {
            isGenerating = generating;
            if (generating) {
                actionBtn.innerHTML = SVG_STOP + '<span>Stop</span>';
                actionBtn.classList.add('stop');
            } else {
                actionBtn.innerHTML = SVG_SEND + '<span>Send</span>';
                actionBtn.classList.remove('stop');
                promptInput.focus();
            }
        }

        window.toggleThinking = function(iterId) {
            const box = document.getElementById('thinking_' + iterId);
            if (box) box.classList.toggle('collapsed');
        };

        function formatInlineMarkdown(escapedLine) {
            const B1 = String.fromCharCode(96);
            let out = escapedLine.split(B1).reduce(function(acc, chunk, idx) {
                return acc + (idx % 2 === 1 ? '<code class="inline-code">' + chunk + '</code>' : chunk);
            }, '');
            out = out.split('**').reduce(function(acc, chunk, idx) {
                return acc + (idx % 2 === 1 ? '<strong>' + chunk + '</strong>' : chunk);
            }, '');
            return out;
        }

        function renderMarkdownTextBlock(rawBlock) {
            const LF = String.fromCharCode(10);
            const lines = rawBlock.split(LF);
            let html = '';
            let listType = null;
            let pLines = [];
            function flushParagraph() {
                if (pLines.length > 0) {
                    html += '<p class="md-p">' + pLines.join('<br>') + '</p>';
                    pLines = [];
                }
            }
            function closeList() {
                if (listType) { html += '</' + listType + '>'; listType = null; }
            }
            for (let i = 0; i < lines.length; i++) {
                const rawLine = lines[i];
                const trimmed = rawLine.trim();
                if (!trimmed) { flushParagraph(); closeList(); continue; }
                if (trimmed === '---' || trimmed === '***') { flushParagraph(); closeList(); html += '<hr class="md-hr">'; continue; }
                const hMatch = rawLine.match(/^(#{1,4})\\s+(.+)$/);
                if (hMatch) {
                    flushParagraph(); closeList();
                    const level = hMatch[1].length;
                    html += '<h' + level + ' class="md-h">' + formatInlineMarkdown(escapeHtml(hMatch[2])) + '</h' + level + '>';
                    continue;
                }
                if (trimmed.startsWith('> ')) {
                    flushParagraph(); closeList();
                    html += '<div class="md-quote">' + formatInlineMarkdown(escapeHtml(trimmed.slice(2))) + '</div>';
                    continue;
                }
                const ulMatch = rawLine.match(/^\\s*[-*]\\s+(.+)$/);
                if (ulMatch) {
                    flushParagraph();
                    if (listType !== 'ul') { closeList(); listType = 'ul'; html += '<ul class="md-list">'; }
                    html += '<li>' + formatInlineMarkdown(escapeHtml(ulMatch[1])) + '</li>';
                    continue;
                }
                const olMatch = rawLine.match(/^\\s*\\d+\\.\\s+(.+)$/);
                if (olMatch) {
                    flushParagraph();
                    if (listType !== 'ol') { closeList(); listType = 'ol'; html += '<ol class="md-list">'; }
                    html += '<li>' + formatInlineMarkdown(escapeHtml(olMatch[1])) + '</li>';
                    continue;
                }
                closeList();
                pLines.push(formatInlineMarkdown(escapeHtml(rawLine)));
            }
            flushParagraph(); closeList();
            return html;
        }

        function renderMarkdown(rawText) {
            if (!rawText) return '';
            const B3 = String.fromCharCode(96, 96, 96);
            const LF = String.fromCharCode(10);
            const parts = rawText.split(B3);
            let html = '';
            for (let i = 0; i < parts.length; i++) {
                if (i % 2 === 1) {
                    const block = parts[i];
                    const firstNewline = block.indexOf(LF);
                    let lang = 'code';
                    let codeContent = block;
                    if (firstNewline !== -1) {
                        lang = block.slice(0, firstNewline).trim() || 'code';
                        codeContent = block.slice(firstNewline + 1);
                    }
                    html += '<div class="code-block-container"><div class="code-header"><span>' + escapeHtml(lang) + '</span>' +
                        '<button class="copy-btn" onclick="copyCode(this)">' + SVG_COPY + '<span>Copy</span></button></div>' +
                        '<pre><code>' + escapeHtml(codeContent) + '</code></pre></div>';
                } else {
                    html += renderMarkdownTextBlock(parts[i]);
                }
            }
            return html;
        }

        window.copyCode = function(btn) {
            const container = btn ? btn.closest('.code-block-container') : null;
            const codeEl = container ? container.querySelector('code') : null;
            if (codeEl) {
                navigator.clipboard.writeText(codeEl.innerText).then(() => {
                    btn.innerHTML = SVG_CHECK + '<span>Copied!</span>';
                    setTimeout(() => { btn.innerHTML = SVG_COPY + '<span>Copy</span>'; }, 1800);
                });
            }
        };

        function appendUserMessage(text) {
            if (welcomeCard) welcomeCard.style.display = 'none';
            const row = document.createElement('div');
            row.className = 'msg-row user-msg';
            row.innerHTML = '<div class="msg-role-tag">You</div><div class="msg-bubble">' + renderMarkdown(text) + '</div>';
            chatContainer.appendChild(row);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        function createAssistantMessage() {
            if (welcomeCard) welcomeCard.style.display = 'none';
            const row = document.createElement('div');
            row.className = 'msg-row assistant-msg';
            row.innerHTML = '<div class="msg-role-tag"><span>LocalForge-AI</span></div><div class="msg-bubble"><span class="content"></span><span class="cursor-blink"></span></div>';
            chatContainer.appendChild(row);
            chatContainer.scrollTop = chatContainer.scrollHeight;
            currentAssistantRow = row;
            currentAssistantBubble = row.querySelector('.content');
            currentAssistantStream = null;
            currentSwarmInlineCard = null;
            currentAssistantText = '';
            return row;
        }

        function ensureStreamContainer() {
            if (!currentAssistantBubble) return null;
            if (!currentAssistantStream) {
                currentAssistantStream = document.createElement('div');
                currentAssistantStream.className = 'md-stream';
                currentAssistantBubble.appendChild(currentAssistantStream);
            }
            return currentAssistantStream;
        }

        function submitPrompt() {
            if (isGenerating) {
                vscode.postMessage({ type: 'stopGeneration' });
                return;
            }
            const text = promptInput.value.trim();
            if (!text) return;
            slashMenu.classList.remove('active');
            promptInput.value = '';
            autoResizePrompt();
            setGeneratingState(true);
            appendUserMessage(text);
            createAssistantMessage();
            switchTab('chat');
            vscode.postMessage({ type: 'sendMessage', text: text, model: modelSelector.value });
        }

        actionBtn.addEventListener('click', submitPrompt);
        promptInput.addEventListener('keydown', (e) => {
            if (slashMenu.classList.contains('active')) {
                const items = slashMenu.querySelectorAll('.slash-item');
                if (e.key === 'ArrowDown' && items.length > 0) {
                    e.preventDefault();
                    slashSelectedIdx = (slashSelectedIdx + 1) % items.length;
                    updateSlashMenu();
                    return;
                }
                if (e.key === 'ArrowUp' && items.length > 0) {
                    e.preventDefault();
                    slashSelectedIdx = (slashSelectedIdx - 1 + items.length) % items.length;
                    updateSlashMenu();
                    return;
                }
                if ((e.key === 'Tab' || e.key === 'Enter') && items.length > 0) {
                    e.preventDefault();
                    promptInput.value = items[slashSelectedIdx].getAttribute('data-cmd') || '';
                    slashMenu.classList.remove('active');
                    autoResizePrompt();
                    return;
                }
                if (e.key === 'Escape') {
                    slashMenu.classList.remove('active');
                    return;
                }
            }
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                submitPrompt();
            }
        });

        refreshBtn.addEventListener('click', () => {
            statusText.innerText = 'Checking...';
            vscode.postMessage({ type: 'refreshStatus' });
        });
        if (statusPill) {
            statusPill.addEventListener('click', () => {
                statusText.innerText = 'Checking...';
                vscode.postMessage({ type: 'refreshStatus' });
            });
        }
        providerSelector.addEventListener('change', (e) => {
            vscode.postMessage({ type: 'selectProvider', provider: e.target.value });
        });
        modelSelector.addEventListener('change', (e) => {
            vscode.postMessage({ type: 'selectModel', model: e.target.value, provider: providerSelector.value });
        });
        newChatBtn.addEventListener('click', () => {
            clearContextWarning();
            if (isGenerating) vscode.postMessage({ type: 'stopGeneration' });
            vscode.postMessage({ type: 'newChat' });
        });
        if (dismissContextWarningBtn) {
            dismissContextWarningBtn.addEventListener('click', () => {
                dismissedContextLevel = lastContextWarningLevel || 'warning';
                if (contextWarningBanner) {
                    contextWarningBanner.className = 'context-warning-banner';
                }
            });
        }
        if (startNewConvBannerBtn) {
            startNewConvBannerBtn.addEventListener('click', () => {
                clearContextWarning();
                if (isGenerating) vscode.postMessage({ type: 'stopGeneration' });
                vscode.postMessage({ type: 'newChat' });
            });
        }
        clearMemoryBtn.addEventListener('click', () => {
            vscode.postMessage({ type: 'clearMemory' });
        });
        if (stopSwarmBtn) {
            stopSwarmBtn.addEventListener('click', () => {
                vscode.postMessage({ type: 'stopSwarm', swarmId: activeSwarmId });
            });
        }
        if (refreshSwarmBtn) {
            refreshSwarmBtn.addEventListener('click', () => {
                if (activeSwarmId) vscode.postMessage({ type: 'refreshSwarm', swarmId: activeSwarmId });
            });
        }

        function setSwarmExportStatus(text, kind) {
            if (!swarmExportStatus) return;
            swarmExportStatus.innerText = text || '';
            swarmExportStatus.className = 'swarm-export-status' + (kind ? ' ' + kind : '');
        }

        function updateExportButtonsState(isExporting) {
            const disabled = !activeSwarmId || !!isExporting;
            [
                exportSwarmJsonBtn,
                exportSwarmMdBtn,
                exportSwarmZipBtn,
                exportBoardJsonBtn,
                exportBoardMdBtn,
                exportBoardZipBtn,
            ].forEach((btn) => {
                if (btn) btn.disabled = disabled;
            });
            document.querySelectorAll('.swarm-export-btn').forEach((btn) => {
                btn.disabled = disabled;
            });
        }

        function getExportFilterMode() {
            const primaryChecked = Boolean(document.getElementById('exportImportantToggle')?.checked);
            const boardChecked = Boolean(document.getElementById('exportBoardImportantToggle')?.checked);
            const drawerChecked = Boolean(document.getElementById('exportDrawerImportantToggle')?.checked);
            return (primaryChecked || boardChecked || drawerChecked) ? 'important' : 'raw';
        }

        window.syncImportantFilterToggles = function(checked) {
            const val = Boolean(checked);
            if (exportImportantToggle) exportImportantToggle.checked = val;
            if (exportBoardImportantToggle) exportBoardImportantToggle.checked = val;
            const drawerToggle = document.getElementById('exportDrawerImportantToggle');
            if (drawerToggle) drawerToggle.checked = val;
        };

        if (exportImportantToggle) {
            exportImportantToggle.addEventListener('change', () => {
                window.syncImportantFilterToggles(Boolean(exportImportantToggle.checked));
            });
        }
        if (exportBoardImportantToggle) {
            exportBoardImportantToggle.addEventListener('change', () => {
                window.syncImportantFilterToggles(Boolean(exportBoardImportantToggle.checked));
            });
        }

        window.exportSwarmLogs = function(mode, format, member, filterOverride) {
            if (!activeSwarmId) {
                setSwarmExportStatus('No active swarm to export.', 'err');
                return;
            }
            const filterMode = filterOverride === 'important'
                ? 'important'
                : (filterOverride === 'raw' ? 'raw' : getExportFilterMode());
            updateExportButtonsState(true);
            setSwarmExportStatus(filterMode === 'important' ? 'Exporting important logs...' : 'Exporting logs...', '');
            vscode.postMessage({
                type: 'exportSwarmLogs',
                swarmId: activeSwarmId,
                mode: mode || 'single',
                format: format || 'json',
                member: member || undefined,
                filter: filterMode,
            });
        };

        window.exportSwarmLogsFromBtn = function(btn) {
            if (!btn) return;
            const mode = btn.getAttribute('data-mode') || 'single';
            const format = btn.getAttribute('data-format') || 'json';
            const member = btn.getAttribute('data-member') || '';
            const filter = btn.getAttribute('data-filter') || '';
            window.exportSwarmLogs(mode, format, member, filter || undefined);
        };

        [
            [exportSwarmJsonBtn, 'single', 'json'],
            [exportSwarmMdBtn, 'single', 'markdown'],
            [exportSwarmZipBtn, 'split', 'json'],
            [exportBoardJsonBtn, 'single', 'json'],
            [exportBoardMdBtn, 'single', 'markdown'],
            [exportBoardZipBtn, 'split', 'json'],
        ].forEach(([btn, mode, format]) => {
            if (btn) {
                btn.addEventListener('click', () => window.exportSwarmLogs(mode, format));
            }
        });

        function postBoardFromInput() {
            if (!boardInput || !activeSwarmId) return;
            const txt = boardInput.value.trim();
            if (!txt) return;
            boardInput.value = '';
            vscode.postMessage({ type: 'postBoardMessage', swarmId: activeSwarmId, content: txt });
        }
        if (boardSendBtn) boardSendBtn.addEventListener('click', postBoardFromInput);
        if (boardInput) {
            boardInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') { e.preventDefault(); postBoardFromInput(); }
            });
        }
        if (boardFilters) {
            boardFilters.querySelectorAll('.board-filter-btn').forEach(btn => {
                btn.addEventListener('click', () => {
                    boardFilters.querySelectorAll('.board-filter-btn').forEach(b => b.classList.remove('active'));
                    btn.classList.add('active');
                    boardFilter = btn.getAttribute('data-filter') || 'all';
                    renderBoard();
                });
            });
        }

        function buildDrawerHeaderHtml(titleText, memberName) {
            const safeMemberAttr = memberName ? ' data-member="' + escapeHtml(memberName) + '"' : '';
            const memberLabel = memberName ? '@' + escapeHtml(memberName) : 'Logs';
            const isImportant = getExportFilterMode() === 'important';
            return '<div class="log-drawer-head">' +
                '<span>' + titleText + '</span>' +
                '<div class="log-drawer-actions">' +
                    '<label class="export-filter-toggle" title="Export only high-signal events"><input id="exportDrawerImportantToggle" type="checkbox"' + (isImportant ? ' checked' : '') + ' onchange="syncImportantFilterToggles(this.checked)" /><span>Important</span></label>' +
                    '<button type="button" class="export-btn" data-mode="single" data-format="json"' + safeMemberAttr + ' onclick="exportSwarmLogsFromBtn(this)" title="Download ' + memberLabel + ' logs as JSON">&#11015; .json</button>' +
                    '<button type="button" class="export-btn" data-mode="single" data-format="markdown"' + safeMemberAttr + ' onclick="exportSwarmLogsFromBtn(this)" title="Download ' + memberLabel + ' logs as Markdown">&#11015; .md</button>' +
                    '<button type="button" class="export-btn" data-mode="split" data-format="json" onclick="exportSwarmLogsFromBtn(this)" title="Download full swarm split ZIP archive">&#11015; Split (.zip)</button>' +
                    '<button type="button" class="link-btn" onclick="closeLogDrawer()">✕ Close</button>' +
                '</div>' +
            '</div>';
        }

        window.inspectWorkerLogs = function(memberName) {
            if (!activeSwarmId) return;
            if (activeLogMember === memberName && swarmLogDrawer && swarmLogDrawer.classList.contains('active') && swarmView.style.display !== 'none') {
                window.closeLogDrawer();
                return;
            }
            activeLogMember = memberName;
            switchTab('swarm');
            renderRoster();
            if (swarmLogDrawer) {
                swarmLogDrawer.classList.add('active');
                swarmLogDrawer.innerHTML = buildDrawerHeaderHtml('Loading logs · @' + escapeHtml(memberName) + '...', memberName);
                swarmLogDrawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
            vscode.postMessage({ type: 'loadWorkerLogs', swarmId: activeSwarmId, member: memberName });
        };

        window.closeLogDrawer = function() {
            activeLogMember = null;
            if (swarmLogDrawer) swarmLogDrawer.classList.remove('active');
            renderRoster();
        };

        window.jumpToSeq = function(seqNum) {
            const el = document.getElementById('board_msg_' + seqNum);
            if (!el) return;
            switchTab('board');
            el.scrollIntoView({ behavior: 'smooth', block: 'center' });
            el.classList.add('highlight');
            setTimeout(() => el.classList.remove('highlight'), 1800);
        };

        function renderStepsHtml(steps) {
            if (!steps || !steps.length) return '';
            const icons = { done: '✓', in_progress: '◉', failed: '✕', skipped: '–', pending: '○' };
            const doneCnt = steps.filter(s => s.status === 'done').length;
            return '<div class="steps-card"><div class="card-title-row"><span>Execution Steps</span><span style="color:var(--lf-muted);font-size:10.5px;">' + doneCnt + '/' + steps.length + '</span></div>' +
                steps.map(s => '<div class="step-row ' + escapeHtml(s.status || 'pending') + '">' +
                    '<span class="step-icon">' + (icons[s.status] || '○') + '</span>' +
                    '<span>' + escapeHtml(s.title || '') + '</span></div>').join('') +
            '</div>';
        }

        function updateSwarmProgress() {
            if (!swarmProgressBar) return;
            if (!currentSteps.length) {
                swarmProgressBar.style.width = activeSwarmStatus === 'completed' ? '100%' : '0%';
                return;
            }
            const doneCnt = currentSteps.filter(s => s.status === 'done' || s.status === 'skipped').length;
            swarmProgressBar.style.width = Math.round((doneCnt / currentSteps.length) * 100) + '%';
        }

        function renderInlineSwarmCard() {
            if (!currentAssistantBubble || !activeSwarmId) return;
            if (!currentSwarmInlineCard) {
                currentSwarmInlineCard = document.createElement('div');
                currentSwarmInlineCard.className = 'swarm-inline-card';
                currentAssistantBubble.appendChild(currentSwarmInlineCard);
            }
            const members = Object.values(swarmMembersMap);
            const chipsHtml = members.map(m =>
                '<span class="agent-chip" onclick="inspectWorkerLogs(' + "'" + escapeHtml(m.name) + "'" + ')" title="Inspect @' + escapeHtml(m.name) + ' logs">' +
                    '<span class="agent-dot ' + escapeHtml(m.status || 'waiting') + '"></span>' +
                    '<span>@' + escapeHtml(m.name) + '</span>' +
                '</span>'
            ).join('');
            currentSwarmInlineCard.innerHTML =
                '<div class="swarm-inline-head">' +
                    '<span class="swarm-inline-title">' + escapeHtml(activeSwarmTitle || 'Swarm Mission') + '</span>' +
                    '<span class="state-badge ' + escapeHtml(activeSwarmStatus) + '">' + escapeHtml(activeSwarmStatus) + '</span>' +
                '</div>' +
                (chipsHtml ? '<div class="swarm-inline-chips">' + chipsHtml + '</div>' : '') +
                renderStepsHtml(currentSteps) +
                '<div class="swarm-inline-links">' +
                    '<button type="button" class="link-btn" onclick="switchTab(' + "'swarm'" + ')">Swarm Overview (' + members.length + ') ↗</button>' +
                    '<button type="button" class="link-btn" onclick="switchTab(' + "'board'" + ')">Message Board (' + boardMessagesList.length + ') ↗</button>' +
                '</div>';
        }

        function renderRoster() {
            const list = Object.values(swarmMembersMap);
            swarmCountBadge.innerText = String(list.length);
            if (!list.length) {
                swarmRoster.innerHTML = '';
                return;
            }
            swarmRoster.innerHTML = list.map(m => {
                const st = m.status || 'waiting';
                const u = m.usage || {};
                const tokStr = u.total_tokens ? (u.total_tokens + ' tok · $' + Number(u.cost_usd || 0).toFixed(4)) : '0 tok';
                const initials = String(m.name || '?').slice(0, 2);
                const isInspecting = activeLogMember === m.name && swarmLogDrawer && swarmLogDrawer.classList.contains('active');
                return '<div class="roster-card' + (isInspecting ? ' inspecting' : '') + '">' +
                    '<div class="roster-top">' +
                        '<div class="roster-id">' +
                            '<span class="roster-avatar">' + escapeHtml(initials) + '</span>' +
                            '<div><div class="roster-name">@' + escapeHtml(m.name) + '</div><div class="roster-role">' + escapeHtml(m.role) + '</div></div>' +
                        '</div>' +
                        '<span class="state-badge ' + escapeHtml(st) + '">' + escapeHtml(st) + '</span>' +
                    '</div>' +
                    '<div class="roster-meta">' +
                        '<div class="roster-pills">' +
                            '<span class="mini-pill">' + escapeHtml(m.provider + ':' + m.model) + '</span>' +
                            '<span class="mini-pill">ws:' + escapeHtml(m.workspace_mode) + '</span>' +
                            '<span class="mini-pill">' + escapeHtml(tokStr) + '</span>' +
                        '</div>' +
                        '<button type="button" class="link-btn" data-member="' + escapeHtml(m.name) + '" onclick="inspectWorkerLogs(this.dataset.member)">' + (isInspecting ? 'Logs ▴' : 'Logs ▾') + '</button>' +
                    '</div>' +
                    (m.error ? '<div style="color:var(--lf-error);font-size:10.5px;">' + escapeHtml(m.error) + '</div>' : '') +
                '</div>';
            }).join('');
            renderInlineSwarmCard();
        }

        function formatBoardContent(content) {
            let esc = escapeHtml(content || '');
            esc = esc.replace(/\\[done\\]/gi, '<span class="done-tag">[done]</span>');
            esc = esc.replace(/@([a-zA-Z0-9_-]+)/g, '<span class="mention-tag">@$1</span>');
            esc = esc.replace(/#(\\d+)/g, '<span class="board-seq" onclick="jumpToSeq($1)">#$1</span>');
            return esc.split(String.fromCharCode(10)).join('<br>');
        }

        function renderBoard() {
            boardCountBadge.innerText = String(boardMessagesList.length);
            const filtered = boardMessagesList.filter(m => {
                if (boardFilter === 'done') return !!m.is_done;
                if (boardFilter === 'coordinator') return m.sender === 'coordinator';
                if (boardFilter === 'workers') return m.sender !== 'coordinator' && m.sender !== 'user';
                return true;
            });
            if (!filtered.length) {
                boardFeed.innerHTML = '<div class="swarm-goal">No board messages match this filter yet.</div>';
                return;
            }
            boardFeed.innerHTML = filtered.map(m =>
                '<div id="board_msg_' + m.seq + '" class="board-msg' + (m.is_done ? ' done-msg' : '') + '">' +
                    '<div class="board-msg-head">' +
                        '<span><span class="board-seq" onclick="jumpToSeq(' + m.seq + ')">#' + m.seq + '</span> <strong>@' + escapeHtml(m.sender) + '</strong></span>' +
                        '<span>' + (m.is_done ? '<span class="done-tag">DONE</span>' : '') + '</span>' +
                    '</div>' +
                    '<div>' + formatBoardContent(m.content) + '</div>' +
                '</div>'
            ).join('');
            boardFeed.scrollTop = boardFeed.scrollHeight;
            renderInlineSwarmCard();
        }

        function formatLogEntry(entry) {
            const p = entry.payload || {};
            const et = entry.event_type || p.event_type || 'log';
            if (et === 'tool_call') {
                return '<div class="log-entry"><strong>→ ' + escapeHtml(p.tool || '') + '</strong> ' + escapeHtml(formatToolArg(p.arguments)) + '</div>';
            }
            if (et === 'tool_result') {
                const cls = p.success ? 'ok' : 'fail';
                const icon = p.success ? '✓' : '✕';
                return '<div class="log-entry ' + cls + '"><strong>' + icon + ' ' + escapeHtml(p.tool || '') + '</strong>: ' + escapeHtml(String(p.output || '').slice(0, 180)) + '</div>';
            }
            if (et === 'thinking') {
                return '<div class="log-entry thought">' + escapeHtml(String(p.text || p.thought || '').slice(0, 220)) + '</div>';
            }
            if (et === 'swarm_board') {
                return '<div class="log-entry"><strong>#' + (p.seq || '?') + '</strong> ' + escapeHtml(String(p.content || '').slice(0, 180)) + '</div>';
            }
            return '<div class="log-entry">[' + escapeHtml(et) + '] ' + escapeHtml(JSON.stringify(p).slice(0, 180)) + '</div>';
        }

        function formatFileChips(files) {
            if (!files || files.length === 0) return '<span style="color:var(--lf-muted);">None</span>';
            return '<div class="file-chip-list">' + files.map(f => '<span class="file-chip">' + escapeHtml(f) + '</span>').join('') + '</div>';
        }

        function formatToolArg(args) {
            if (!args || typeof args !== 'object') return '';
            if (args.path) return String(args.path);
            if (args.file_path) return String(args.file_path);
            if (args.name) return String(args.name);
            if (args.command) return String(args.command);
            if (args.query) return String(args.query);
            const str = JSON.stringify(args);
            return str === '{}' ? '' : (str.length > 52 ? str.slice(0, 52) + '...' : str);
        }

        window.addEventListener('message', (event) => {
            const message = event.data;
            switch (message.type) {
                case 'statusUpdate': {
                    const health = message.health;
                    const error = message.error;
                    const models = message.models || [];
                    diagnosticsBanner.className = 'diagnostics-banner';
                    diagnosticsBanner.style.display = 'none';

                    if (health) {
                        const activeProv = health.active_provider || 'deepseek';
                        const activeMod = health.active_model || health.ollama.active_model;
                        activeContextProvider = activeProv;
                        if (activeMod) activeContextModel = activeMod;
                        if (providerSelector) providerSelector.value = activeProv;

                        if (health.status === 'healthy') {
                            statusPill.className = 'status-pill connected';
                            statusText.innerText = activeProv.toUpperCase() + ' Online';
                        } else {
                            statusPill.className = 'status-pill degraded';
                            statusText.innerText = activeProv === 'ollama' ? 'Ollama Offline' : 'Key Needed';
                            const provInfo = (health.providers && health.providers[activeProv]) || {};
                            diagnosticsBanner.className = 'diagnostics-banner warning';
                            diagnosticsBanner.innerText = provInfo.error || health.ollama.error || ('Configure ' + activeProv + ' API key in Settings.');
                        }

                        if (health.usage && usageBadge) {
                            usageBadge.innerText = formatUsageSummary(health.usage);
                            usageBadge.title = formatUsageTooltip(health.usage);
                        }

                        if (models.length > 0) {
                            modelSelector.innerHTML = '';
                            models.forEach(m => {
                                const opt = document.createElement('option');
                                const prov = m.provider || activeProv;
                                opt.value = prov + ':' + m.name;
                                const lockTag = m.configured === false ? ' [key needed]' : '';
                                opt.innerText = (m.display_name || m.name) + ' [' + prov + ']' + lockTag;
                                if (m.is_active || (prov === activeProv && m.name === activeMod)) {
                                    opt.selected = true;
                                }
                                modelSelector.appendChild(opt);
                            });
                        }

                        if (workspaceBadge) {
                            if (message.summary && message.summary.workspace_root) {
                                const sum = message.summary;
                                const langs = Object.keys(sum.languages || {}).slice(0, 2).join(', ') || 'General';
                                const folder = (sum.workspace_root || '').split(String.fromCharCode(92)).join('/').split('/').pop() || 'workspace';
                                workspaceBadge.innerText = folder + ' · ' + langs + ' (' + sum.total_files_scanned + ' files)';
                            } else if (health.workspace_root) {
                                const folder = (health.workspace_root || '').split(String.fromCharCode(92)).join('/').split('/').pop() || 'workspace';
                                workspaceBadge.innerText = folder;
                            } else {
                                workspaceBadge.innerText = 'No workspace open';
                            }
                        }
                    } else {
                        statusPill.className = 'status-pill offline';
                        statusText.innerText = 'Backend Offline';
                        diagnosticsBanner.className = 'diagnostics-banner error';
                        diagnosticsBanner.innerText = error || 'Cannot connect to LocalForge backend at 127.0.0.1:8765';
                        if (workspaceBadge) workspaceBadge.innerText = 'Backend offline';
                        if (isGenerating) {
                            setGeneratingState(false);
                            if (activityBar) activityBar.classList.remove('active');
                            if (stopSwarmBtn) stopSwarmBtn.style.display = 'none';
                            if (currentAssistantBubble) {
                                const cursor = currentAssistantBubble.parentElement.querySelector('.cursor-blink');
                                if (cursor) cursor.remove();
                                const errDiv = document.createElement('div');
                                errDiv.className = 'agent-error-box';
                                errDiv.innerText = 'Backend went offline mid-stream. Restart the backend and retry.';
                                currentAssistantBubble.appendChild(errDiv);
                            }
                            currentAssistantBubble = null;
                            currentAssistantStream = null;
                            currentAssistantRow = null;
                            currentSwarmInlineCard = null;
                        }
                    }
                    break;
                }

                case 'settingsLoaded': {
                    const s = message.settings || {};
                    if (s.activeProvider) activeContextProvider = s.activeProvider;
                    if (s.defaultModel) activeContextModel = s.defaultModel;
                    if (s.contextWindow !== undefined) configuredContextWindow = Number(s.contextWindow) || 4096;
                    if (set_backendUrl && s.backendUrl !== undefined) set_backendUrl.value = s.backendUrl;
                    if (set_activeProvider && s.activeProvider !== undefined) set_activeProvider.value = s.activeProvider;
                    if (set_defaultModel && s.defaultModel !== undefined) set_defaultModel.value = s.defaultModel;
                    if (set_coordinatorModel && s.coordinatorModel !== undefined) set_coordinatorModel.value = s.coordinatorModel;
                    if (set_workerModel && s.workerModel !== undefined) set_workerModel.value = s.workerModel;
                    if (set_verifierModel && s.verifierModel !== undefined) set_verifierModel.value = s.verifierModel;
                    if (set_swarmWorkspaceMode && s.swarmDefaultWorkspaceMode !== undefined) set_swarmWorkspaceMode.value = s.swarmDefaultWorkspaceMode;
                    if (set_ollamaUrl && s.ollamaUrl !== undefined) set_ollamaUrl.value = s.ollamaUrl;
                    if (set_streamingEnabled && s.streamingEnabled !== undefined) set_streamingEnabled.checked = !!s.streamingEnabled;
                    if (s.swarmMaxConcurrentWorkers !== undefined) {
                        if (set_swarmMaxWorkers) set_swarmMaxWorkers.value = s.swarmMaxConcurrentWorkers;
                        if (set_swarmMaxWorkers_slider) set_swarmMaxWorkers_slider.value = s.swarmMaxConcurrentWorkers;
                        if (swarm_workers_badge) swarm_workers_badge.innerText = s.swarmMaxConcurrentWorkers + ' workers';
                    }
                    if (s.keyStatus) {
                        for (const p of ['deepseek', 'gemini', 'openai', 'anthropic', 'openrouter']) {
                            const b = document.getElementById('badge_key_' + p);
                            if (b) {
                                b.innerText = s.keyStatus[p] ? 'Configured ✓' : 'Not set';
                                b.className = 'badge-tag ' + (s.keyStatus[p] ? 'rec' : 'adv');
                            }
                        }
                    }
                    if (s.maxIterations !== undefined) {
                        if (set_maxIterations) set_maxIterations.value = s.maxIterations;
                        if (set_maxIterations_slider) set_maxIterations_slider.value = s.maxIterations;
                        if (iter_badge) iter_badge.innerText = s.maxIterations + ' cycles';
                    }
                    if (s.maxRepairAttempts !== undefined) {
                        if (set_maxRepairAttempts) set_maxRepairAttempts.value = s.maxRepairAttempts;
                        if (set_maxRepairAttempts_slider) set_maxRepairAttempts_slider.value = s.maxRepairAttempts;
                        if (repair_badge) repair_badge.innerText = s.maxRepairAttempts + ' attempts';
                    }
                    const apMode = s.approvalMode || (s.autoApprove ? 'turbo' : 'auto');
                    syncApprovalModeUi(apMode);
                    if (s.contextWindow !== undefined) {
                        if (set_contextWindow) set_contextWindow.value = s.contextWindow;
                        if (set_contextWindow_slider) set_contextWindow_slider.value = s.contextWindow;
                        if (ctx_badge) ctx_badge.innerText = s.contextWindow + ' tokens';
                    }
                    if (s.maxObservationChars !== undefined) {
                        if (set_maxObservationChars) set_maxObservationChars.value = s.maxObservationChars;
                        if (set_maxObservationChars_slider) set_maxObservationChars_slider.value = s.maxObservationChars;
                        if (obs_badge) obs_badge.innerText = s.maxObservationChars + ' chars';
                    }
                    if (s.requestTimeout !== undefined) {
                        if (set_requestTimeout) set_requestTimeout.value = s.requestTimeout;
                        if (set_requestTimeout_slider) set_requestTimeout_slider.value = s.requestTimeout;
                        if (timeout_badge) timeout_badge.innerText = s.requestTimeout + ' sec';
                    }
                    if (s.numPredict !== undefined) {
                        if (set_numPredict) set_numPredict.value = s.numPredict;
                        if (set_numPredict_slider) set_numPredict_slider.value = s.numPredict;
                        if (np_badge) np_badge.innerText = s.numPredict + ' tok';
                    }
                    if (set_disableThinking && s.disableThinking !== undefined) set_disableThinking.checked = !!s.disableThinking;
                    if (set_keepAlive && s.keepAlive !== undefined) set_keepAlive.value = s.keepAlive;
                    if (set_numThread && s.numThread !== undefined) set_numThread.value = s.numThread;
                    break;
                }

                case 'usageUpdate': {
                    if (message.usage && usageBadge) {
                        usageBadge.innerText = formatUsageSummary(message.usage);
                        usageBadge.title = formatUsageTooltip(message.usage);
                    }
                    if (message.usage) {
                        updateContextIndicatorFromUsage(message.usage, message.contextWindow, message.model, message.isSingleTurn);
                    }
                    break;
                }

                case 'contextWarning': {
                    hasExplicitContextWarning = true;
                    showContextWarning(message.warning);
                    break;
                }

                case 'streamStart': {
                    hasExplicitContextWarning = false;
                    break;
                }

                case 'streamToken': {
                    currentAssistantText += message.token;
                    const streamEl = ensureStreamContainer();
                    if (streamEl) {
                        streamEl.innerHTML = renderMarkdown(currentAssistantText);
                        scrollChatSmart();
                    }
                    break;
                }

                case 'streamDone': {
                    if (currentAssistantBubble) {
                        const text = message.fullText || currentAssistantText;
                        if (text) {
                            const streamEl = ensureStreamContainer();
                            if (streamEl) streamEl.innerHTML = renderMarkdown(text);
                        }
                        const cursor = currentAssistantBubble.parentElement.querySelector('.cursor-blink');
                        if (cursor) cursor.remove();
                    }
                    if (activityBar) activityBar.classList.remove('active');
                    if (stopSwarmBtn) stopSwarmBtn.style.display = 'none';
                    setGeneratingState(false);
                    currentAssistantBubble = null;
                    currentAssistantStream = null;
                    currentAssistantRow = null;
                    currentSwarmInlineCard = null;
                    break;
                }

                case 'streamStopped': {
                    if (currentAssistantBubble) {
                        const cursor = currentAssistantBubble.parentElement.querySelector('.cursor-blink');
                        if (cursor) cursor.remove();
                    }
                    if (activityBar) activityBar.classList.remove('active');
                    if (stopSwarmBtn) stopSwarmBtn.style.display = 'none';
                    if (activeSwarmStatus === 'running') {
                        activeSwarmStatus = 'stopped';
                        swarmStatusBadge.innerText = 'stopped';
                        swarmStatusBadge.className = 'state-badge stopped';
                    }
                    setGeneratingState(false);
                    currentAssistantBubble = null;
                    currentAssistantStream = null;
                    currentAssistantRow = null;
                    currentSwarmInlineCard = null;
                    break;
                }

                case 'streamError': {
                    if (currentAssistantBubble) {
                        const errDiv = document.createElement('div');
                        errDiv.className = 'agent-error-box';
                        errDiv.innerHTML = '<strong>Error:</strong> ' + escapeHtml(message.error);
                        currentAssistantBubble.appendChild(errDiv);
                        const cursor = currentAssistantBubble.parentElement.querySelector('.cursor-blink');
                        if (cursor) cursor.remove();
                    }
                    if (activityBar) activityBar.classList.remove('active');
                    setGeneratingState(false);
                    currentAssistantBubble = null;
                    currentAssistantStream = null;
                    currentAssistantRow = null;
                    currentSwarmInlineCard = null;
                    break;
                }

                case 'clearMessages': {
                    clearContextWarning();
                    chatContainer.innerHTML = '';
                    if (welcomeCard) {
                        welcomeCard.style.display = 'flex';
                        chatContainer.appendChild(welcomeCard);
                    }
                    activeSwarmId = null;
                    activeSwarmTitle = '';
                    activeSwarmStatus = 'idle';
                    currentSteps = [];
                    swarmMembersMap = {};
                    boardMessagesList = [];
                    if (swarmStepsBox) swarmStepsBox.innerHTML = '';
                    if (swarmTitleEl) swarmTitleEl.innerText = 'No active swarm';
                    if (swarmStatusBadge) { swarmStatusBadge.innerText = 'idle'; swarmStatusBadge.className = 'state-badge waiting'; }
                    if (swarmLogDrawer) swarmLogDrawer.classList.remove('active');
                    setSwarmExportStatus('', '');
                    updateExportButtonsState(false);
                    renderRoster();
                    renderBoard();
                    updateSwarmProgress();
                    if (activityBar) activityBar.classList.remove('active');
                    setGeneratingState(false);
                    currentAssistantBubble = null;
                    currentAssistantStream = null;
                    currentAssistantRow = null;
                    currentSwarmInlineCard = null;
                    break;
                }

                case 'approvalsUpdate': {
                    renderApprovals(message.approvals || []);
                    break;
                }

                case 'swarmSnapshot': {
                    if (message.swarm) {
                        activeSwarmId = message.swarm.swarm_id || activeSwarmId;
                        activeSwarmTitle = message.swarm.title || 'Swarm';
                        activeSwarmStatus = message.swarm.status || 'completed';
                        swarmTitleEl.innerText = activeSwarmTitle;
                        swarmGoalEl.innerText = message.swarm.goal || '';
                        swarmStatusBadge.innerText = activeSwarmStatus;
                        swarmStatusBadge.className = 'state-badge ' + escapeHtml(activeSwarmStatus);
                        currentSteps = message.swarm.steps || [];
                        if (swarmStepsBox) swarmStepsBox.innerHTML = renderStepsHtml(currentSteps);
                        updateSwarmProgress();
                        if (stopSwarmBtn) stopSwarmBtn.style.display = activeSwarmStatus === 'running' ? 'inline-flex' : 'none';
                    }
                    swarmMembersMap = {};
                    (message.members || []).forEach(m => {
                        swarmMembersMap[m.name] = {
                            ...m,
                            usage: m.usage || { total_tokens: (m.tokens_in || 0) + (m.tokens_out || 0), cost_usd: m.cost_usd || 0 }
                        };
                    });
                    renderRoster();
                    boardMessagesList = message.board || [];
                    renderBoard();
                    updateExportButtonsState(false);
                    break;
                }

                case 'workerLogsLoaded': {
                    const logs = message.logs || [];
                    swarmLogDrawer.classList.add('active');
                    const hdr = buildDrawerHeaderHtml(
                        'Logs · @' + escapeHtml(message.member || 'all') + ' (' + logs.length + ')',
                        message.member || ''
                    );
                    if (!logs.length) {
                        swarmLogDrawer.innerHTML = hdr + '<div style="color:var(--lf-muted);">No logs recorded yet.</div>';
                    } else {
                        swarmLogDrawer.innerHTML = hdr + logs.map(formatLogEntry).join('');
                    }
                    swarmLogDrawer.scrollTop = swarmLogDrawer.scrollHeight;
                    swarmLogDrawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    renderRoster();
                    break;
                }

                case 'swarmLogsExported': {
                    updateExportButtonsState(false);
                    if (message.ok) {
                        setSwarmExportStatus('Saved ' + (message.filename || 'logs'), 'ok');
                    } else if (message.cancelled) {
                        setSwarmExportStatus('Export cancelled.', '');
                    } else {
                        setSwarmExportStatus('Export failed: ' + (message.error || 'Unknown error'), 'err');
                    }
                    break;
                }

                case 'agentEvent': {
                    handleAgentEvent(message.eventType, message.data);
                    break;
                }

                case 'assistantRoute': {
                    if (currentAssistantBubble && (message.mode === 'agent' || message.mode === 'swarm')) {
                        const chip = document.createElement('div');
                        chip.className = 'route-chip' + (message.mode === 'swarm' ? ' swarm' : '');
                        chip.innerText = message.mode === 'swarm' ? 'Swarm Active' : 'Using tools';
                        currentAssistantBubble.appendChild(chip);
                    }
                    break;
                }

                case 'streamModelInfo': {
                    if (message.provider) activeContextProvider = message.provider;
                    if (message.model) activeContextModel = message.model;
                    if (currentAssistantRow && message.model) {
                        const roleTag = currentAssistantRow.querySelector('.msg-role-tag');
                        if (roleTag && !roleTag.querySelector('.version-tag')) {
                            const tag = document.createElement('span');
                            tag.className = 'version-tag';
                            tag.innerText = (message.provider ? message.provider + ':' : '') + message.model;
                            roleTag.appendChild(tag);
                        }
                    }
                    break;
                }
            }
        });

        function handleAgentEvent(eventType, data) {
            if (!data) return;

            if (eventType === 'activity') {
                if (activityBar && activityPhase && activityMsg) {
                    activityBar.classList.add('active');
                    activityPhase.innerText = data.phase || 'WORKING';
                    activityMsg.innerText = data.message || '';
                }
                return;
            }
            if (eventType === 'context_warning') {
                hasExplicitContextWarning = true;
                showContextWarning(data);
                return;
            }
            if (eventType === 'usage' && usageBadge) {
                usageBadge.innerText = formatUsageSummary(data);
                usageBadge.title = formatUsageTooltip(data);
                updateContextIndicatorFromUsage(data, data.context_window, activeContextModel, false);
                return;
            }
            if (eventType === 'swarm_init') {
                activeSwarmId = data.swarm_id;
                activeSwarmTitle = data.title || 'Swarm';
                activeSwarmStatus = 'running';
                currentSteps = [];
                swarmMembersMap = {};
                boardMessagesList = [];
                swarmTitleEl.innerText = activeSwarmTitle;
                swarmGoalEl.innerText = data.goal || '';
                swarmStatusBadge.innerText = 'running';
                swarmStatusBadge.className = 'state-badge running';
                if (swarmStepsBox) swarmStepsBox.innerHTML = '';
                updateSwarmProgress();
                if (stopSwarmBtn) stopSwarmBtn.style.display = 'inline-flex';
                setSwarmExportStatus('', '');
                updateExportButtonsState(false);
                renderRoster();
                renderBoard();
                renderInlineSwarmCard();
                return;
            }
            if (eventType === 'swarm_title') {
                activeSwarmTitle = data.title || activeSwarmTitle;
                swarmTitleEl.innerText = activeSwarmTitle;
                renderInlineSwarmCard();
                return;
            }
            if (eventType === 'swarm_status') {
                activeSwarmStatus = data.status || activeSwarmStatus;
                swarmStatusBadge.innerText = activeSwarmStatus;
                swarmStatusBadge.className = 'state-badge ' + escapeHtml(activeSwarmStatus);
                if (stopSwarmBtn && activeSwarmStatus !== 'running') stopSwarmBtn.style.display = 'none';
                updateSwarmProgress();
                renderInlineSwarmCard();
                return;
            }
            if (eventType === 'swarm_member') {
                swarmMembersMap[data.name] = data;
                renderRoster();
                return;
            }
            if (eventType === 'swarm_board') {
                boardMessagesList.push(data);
                renderBoard();
                return;
            }
            if (eventType === 'swarm_worker_log') {
                if (swarmLogDrawer.classList.contains('active') && (!activeLogMember || activeLogMember === data.member)) {
                    swarmLogDrawer.insertAdjacentHTML('beforeend', formatLogEntry({ event_type: data.event_type, payload: data }));
                    swarmLogDrawer.scrollTop = swarmLogDrawer.scrollHeight;
                }
                return;
            }
            if (eventType === 'steps') {
                currentSteps = data.steps || [];
                const html = renderStepsHtml(currentSteps);
                if (swarmStepsBox) swarmStepsBox.innerHTML = html;
                updateSwarmProgress();
                if (activeSwarmId) {
                    renderInlineSwarmCard();
                } else if (currentAssistantBubble) {
                    let existing = currentAssistantBubble.querySelector('.steps-card');
                    if (existing) existing.outerHTML = html;
                    else if (html) currentAssistantBubble.insertAdjacentHTML('beforeend', html);
                }
                return;
            }

            if (!currentAssistantBubble) return;

            if (eventType === 'plan') {
                const stepsHtml = (data.required_changes || []).map(s => '<li>' + escapeHtml(s) + '</li>').join('');
                const card = document.createElement('div');
                card.className = 'plan-card';
                card.innerHTML = '<div class="card-title-row"><span>Execution Plan</span></div>' +
                    '<div class="meta-kv"><span class="meta-label">Objective</span><span>' + escapeHtml(data.objective || '') + '</span></div>' +
                    ((data.files_to_create && data.files_to_create.length) ? '<div class="meta-kv"><span class="meta-label">Files to Create</span>' + formatFileChips(data.files_to_create) + '</div>' : '') +
                    ((data.files_to_modify && data.files_to_modify.length) ? '<div class="meta-kv"><span class="meta-label">Files to Modify</span>' + formatFileChips(data.files_to_modify) + '</div>' : '') +
                    (stepsHtml ? '<div class="meta-kv"><span class="meta-label">Steps</span><ul class="md-list">' + stepsHtml + '</ul></div>' : '');
                currentAssistantBubble.appendChild(card);
            } else if (eventType === 'thinking') {
                const iterId = data.iteration !== undefined ? data.iteration : 'plan';
                let box = document.getElementById('thinking_' + iterId);
                if (!box) {
                    const newBox = document.createElement('div');
                    newBox.className = 'thinking-box';
                    newBox.id = 'thinking_' + iterId;
                    newBox.innerHTML =
                        '<div class="thinking-header" data-iter="' + escapeHtml(iterId) + '" onclick="toggleThinking(this.dataset.iter)">' +
                            '<span class="thinking-pulse"></span><span class="thinking-label">Thinking</span>' +
                            '<span class="thinking-chevron">' + SVG_CHEVRON + '</span></div>' +
                        '<div class="thinking-body"><div class="thinking-text" id="thinking_text_' + iterId + '"></div></div>';
                    currentAssistantBubble.appendChild(newBox);
                }
                const textElem = document.getElementById('thinking_text_' + iterId);
                if (textElem && data.thought) textElem.innerText = data.thought;
            } else if (eventType === 'thought') {
                const iterId = data.iteration !== undefined ? data.iteration : 'plan';
                const box = document.getElementById('thinking_' + iterId);
                if (box) {
                    const pulse = box.querySelector('.thinking-pulse');
                    if (pulse) pulse.remove();
                    const label = box.querySelector('.thinking-label');
                    if (label) label.innerText = 'Thought Process';
                    const textElem = document.getElementById('thinking_text_' + iterId);
                    if (textElem && data.thought) textElem.innerText = data.thought;
                }
            } else if (eventType === 'tool_call') {
                toolCallSeq += 1;
                const argPreview = formatToolArg(data.arguments);
                const pill = document.createElement('div');
                pill.className = 'tool-pill';
                pill.dataset.toolKey = String(data.iteration) + '_' + String(data.tool);
                pill.onclick = function() { pill.classList.toggle('expanded'); };
                pill.innerHTML = '<div class="tool-pill-head"><div class="tool-pill-main"><span class="tool-name">' + escapeHtml(data.tool) + '</span>' +
                    (argPreview ? '<span class="tool-arg">' + escapeHtml(argPreview) + '</span>' : '') +
                    '</div><span class="tool-status"><span class="activity-spinner" style="width:10px;height:10px;"></span></span></div>' +
                    '<div class="tool-output"></div>';
                currentAssistantBubble.appendChild(pill);
            } else if (eventType === 'tool_result') {
                const key = String(data.iteration) + '_' + String(data.tool);
                const candidates = currentAssistantBubble.querySelectorAll('.tool-pill');
                let targetPill = null;
                for (let idx = candidates.length - 1; idx >= 0; idx--) {
                    if (candidates[idx].dataset.toolKey === key && !candidates[idx].classList.contains('ok') && !candidates[idx].classList.contains('fail')) {
                        targetPill = candidates[idx];
                        break;
                    }
                }
                if (targetPill) {
                    targetPill.classList.add(data.success ? 'ok' : 'fail');
                    const statusEl = targetPill.querySelector('.tool-status');
                    if (statusEl) statusEl.innerHTML = data.success ? SVG_CHECK : SVG_CROSS;
                    const outEl = targetPill.querySelector('.tool-output');
                    if (outEl && data.output) outEl.innerText = String(data.output).slice(0, 1200);
                }
            } else if (eventType === 'report') {
                const tests = (data.tests_performed || []).join(', ') || 'None';
                const card = document.createElement('div');
                card.className = 'report-card';
                card.innerHTML = '<div class="card-title-row">' + SVG_CHECK + '<span>Completion Report</span></div>' +
                    '<div class="meta-kv"><span class="meta-label">Summary</span><div class="markdown-body">' + renderMarkdown(data.summary || '') + '</div></div>' +
                    ((data.files_created && data.files_created.length) ? '<div class="meta-kv"><span class="meta-label">Files Created</span>' + formatFileChips(data.files_created) + '</div>' : '') +
                    ((data.files_modified && data.files_modified.length) ? '<div class="meta-kv"><span class="meta-label">Files Modified</span>' + formatFileChips(data.files_modified) + '</div>' : '') +
                    '<div class="meta-kv"><span class="meta-label">Tests / Status</span><span>' + escapeHtml(tests) + (data.test_results ? ' — ' + escapeHtml(data.test_results) : '') + '</span></div>';
                currentAssistantBubble.appendChild(card);
            } else if (eventType === 'error') {
                const errBox = document.createElement('div');
                errBox.className = 'agent-error-box';
                errBox.innerHTML = '<strong>Execution Stopped:</strong> ' + escapeHtml(data.error || 'Task encountered an error.');
                currentAssistantBubble.appendChild(errBox);
                if (activityBar) activityBar.classList.remove('active');
                setGeneratingState(false);
            }
            scrollChatSmart();
        }

        function formatDiffHtml(diffText) {
            if (!diffText) return '(No diff details)';
            return diffText.split(String.fromCharCode(10)).map(line => {
                const esc = escapeHtml(line);
                if (line.startsWith('+') && !line.startsWith('+++')) return '<span class="diff-line-add">' + esc + '</span>';
                if (line.startsWith('-') && !line.startsWith('---')) return '<span class="diff-line-del">' + esc + '</span>';
                return esc;
            }).join(String.fromCharCode(10));
        }

        window.resolveApproval = function(requestId, approved) {
            vscode.postMessage({ type: 'resolveApproval', requestId: requestId, approved: approved });
        };
        window.openNativeDiff = function(requestId) {
            vscode.postMessage({ type: 'openNativeDiff', requestId: requestId });
        };

        function renderApprovals(approvals) {
            if (!approvalPanel) return;
            if (!approvals || approvals.length === 0) {
                approvalPanel.innerHTML = '';
                approvalPanel.classList.remove('active');
                return;
            }
            approvalPanel.classList.add('active');
            let html = '<div class="approval-panel-title"><span>Pending Approval (' + approvals.length + ')</span></div>';
            approvals.forEach(req => {
                const target = req.relative_path || req.command || 'Operation';
                const hasFileDiff = req.operation !== 'EXECUTE_COMMAND' && req.operation !== 'INSTALL_DEPENDENCY';
                html += '<div class="approval-card">' +
                    '<div class="approval-header">' +
                        '<span class="approval-target"><span class="op-badge">' + escapeHtml(req.operation) + '</span><span class="approval-target-name">' + escapeHtml(target) + '</span></span>' +
                        '<span class="diff-stats"><span class="stat-add">+' + req.additions + '</span> / <span class="stat-del">-' + req.deletions + '</span></span>' +
                    '</div>' +
                    (req.description ? '<div class="approval-desc">' + escapeHtml(req.description) + '</div>' : '') +
                    '<div class="approval-diff">' + formatDiffHtml(req.diff || '') + '</div>' +
                    '<div class="approval-actions">' +
                        '<button class="btn-approve" data-id="' + escapeHtml(req.id) + '" onclick="resolveApproval(this.dataset.id, true)">✓ Approve</button>' +
                        '<button class="btn-reject" data-id="' + escapeHtml(req.id) + '" onclick="resolveApproval(this.dataset.id, false)">✕ Reject</button>' +
                        (hasFileDiff ? '<button class="btn-diff" data-id="' + escapeHtml(req.id) + '" onclick="openNativeDiff(this.dataset.id)">◫ Diff</button>' : '') +
                    '</div></div>';
            });
            approvalPanel.innerHTML = html;
        }

        vscode.postMessage({ type: 'loadSettings' });
        vscode.postMessage({ type: 'refreshStatus' });
        setInterval(() => { vscode.postMessage({ type: 'refreshStatus' }); }, 8000);
    </script>
</body>
</html>`;
    }
}
