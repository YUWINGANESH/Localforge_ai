import './vscodeMock';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mockState, resetMockState, vscodeMock } from './vscodeMock';
import { activate } from '../extension';
import { BackendService, ContextWarningPayload, computeContextWarning, getModelContextWindow } from '../services/backendService';
import { DiffContentProvider } from '../providers/diffContentProvider';
import { SidebarViewProvider } from '../providers/sidebarViewProvider';

function createFakeStream(chunks: string[]) {
    const encoder = new TextEncoder();
    let idx = 0;
    return new ReadableStream({
        pull(controller) {
            if (idx < chunks.length) {
                controller.enqueue(encoder.encode(chunks[idx++]));
            } else {
                controller.close();
            }
        }
    });
}

test('Extension activation & sidebar/command registration', () => {
    resetMockState();
    const fakeContext: any = {
        extensionUri: vscodeMock.Uri.file('c:/dev2/extension'),
        subscriptions: [],
    };

    activate(fakeContext);

    // 1. Sidebar registered
    assert.equal(mockState.registeredProviders.length, 1);
    assert.equal(mockState.registeredProviders[0].viewId, 'localforge-ai-sidebar');

    // 2. Diff content provider registered
    assert.ok(mockState.textDocumentProviders.has('localforge-diff'));

    // 3. Commands registered
    assert.ok(mockState.registeredCommands.has('localforge.checkStatus'));
    assert.ok(mockState.registeredCommands.has('localforge.refreshModels'));
    assert.ok(mockState.registeredCommands.has('localforge.newChat'));
    assert.ok(fakeContext.subscriptions.length >= 5);
});

test('BackendService health check & model discovery', async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async (url: string) => {
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy',
                app_name: 'LocalForge-AI',
                version: '2.0.0',
                timestamp: new Date().toISOString(),
                python_version: '3.13.17',
                ollama: { connected: true, base_url: 'http://127.0.0.1:11434', active_model: 'qwen2.5-coder:7b', active_model_installed: true }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models')) {
            return new Response(JSON.stringify({
                connected: true,
                active_model: 'qwen2.5-coder:7b',
                total_count: 1,
                models: [{ name: 'qwen2.5-coder:7b', is_active: true }]
            }), { status: 200 });
        }
        return new Response('Not Found', { status: 404 });
    }) as any;

    try {
        const svc = new BackendService();
        const health = await svc.checkHealth();
        assert.equal(health.ok, true);
        assert.equal(health.data?.status, 'healthy');
        assert.equal(health.data?.ollama.connected, true);

        const models = await svc.listModels();
        assert.equal(models.connected, true);
        assert.equal(models.models.length, 1);
        assert.equal(models.models[0].name, 'qwen2.5-coder:7b');
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('BackendService streaming SSE chat responses & cancellation', async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async (url: string, init?: RequestInit) => {
        if (url.endsWith('/api/chat')) {
            return new Response(
                createFakeStream([
                    'event: start\ndata: {"model":"qwen2.5-coder:7b"}\n\n',
                    'event: token\ndata: {"token":"Hello"}\n\n',
                    'event: token\ndata: {"token":" LocalForge"}\n\n',
                    'event: done\ndata: {"full_text":"Hello LocalForge"}\n\n',
                ]),
                { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
            );
        }
        if (url.endsWith('/api/chat/stop')) {
            return new Response(JSON.stringify({ status: 'stopped' }), { status: 200 });
        }
        return new Response('', { status: 404 });
    }) as any;

    try {
        const svc = new BackendService();
        const receivedTokens: string[] = [];
        let startModel = '';
        let finalText = '';

        await svc.streamChat('sess1', 'Say hi', {
            onStart: (m) => { startModel = m; },
            onToken: (t) => { receivedTokens.push(t); },
            onDone: (full) => { finalText = full; },
            onError: (err) => { assert.fail(`Unexpected error: ${err}`); }
        });

        assert.equal(startModel, 'qwen2.5-coder:7b');
        assert.deepEqual(receivedTokens, ['Hello', ' LocalForge']);
        assert.equal(finalText, 'Hello LocalForge');

        // Test stop/cancellation API call
        const stopped = await svc.stopChat('sess1');
        assert.equal(stopped, true);
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('Sidebar webview interaction: Chat messaging, Approvals, Diff Display, Cancellation', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    const postedToWebview: any[] = [];
    let messageHandler: ((data: any) => Promise<void>) | null = null;
    let resolvedCalls: any[] = [];
    let stopAssistantCalled = false;

    globalThis.fetch = (async (url: string, init?: RequestInit) => {
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy', app_name: 'LocalForge-AI', version: '2.0.0', timestamp: '', python_version: '3.13',
                ollama: { connected: true, base_url: 'http://127.0.0.1:11434', active_model: 'qwen2.5-coder:7b', active_model_installed: true }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models')) {
            return new Response(JSON.stringify({ connected: true, active_model: 'qwen2.5-coder:7b', models: [], total_count: 0 }), { status: 200 });
        }
        if (url.endsWith('/api/context/summary')) {
            return new Response(JSON.stringify({ workspace_root: 'c:/dev2', languages: { Python: 5 }, total_files_scanned: 5, frameworks: [], entry_points: [], config_files: [], test_directories: [], structure_tree: '' }), { status: 200 });
        }
        if (url.includes('/api/context/workspace')) {
            return new Response(JSON.stringify({ status: 'success' }), { status: 200 });
        }
        if (url.endsWith('/api/approvals')) {
            return new Response(JSON.stringify([{
                id: 'req-123',
                operation: 'EDIT_FILE',
                relative_path: 'app.py',
                original_content: 'x = 1',
                proposed_content: 'x = 2',
                diff: '--- a/app.py\n+++ b/app.py\n-x = 1\n+x = 2',
                additions: 1,
                deletions: 1,
                status: 'PENDING',
                description: 'Update x to 2',
                created_at: new Date().toISOString(),
            }]), { status: 200 });
        }
        if (url.endsWith('/api/approvals/req-123/resolve')) {
            resolvedCalls.push(JSON.parse(init?.body as string));
            return new Response(JSON.stringify({ success: true, operation: 'EDIT_FILE', file_path: 'c:/dev2/app.py', relative_path: 'app.py', message: 'Successfully applied edit to app.py.', approval_required: false }), { status: 200 });
        }
        if (url.endsWith('/api/assistant/stop')) {
            stopAssistantCalled = true;
            return new Response(JSON.stringify({ status: 'stopped' }), { status: 200 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const diffProvider = new DiffContentProvider();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc, diffProvider);

        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => { postedToWebview.push(msg); },
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };

        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);

        // Allow async updateStatus() to complete
        await new Promise((r) => setTimeout(r, 30));

        // Verify sidebar HTML contains chat & approval elements
        assert.ok(mockWebviewView.webview.html.includes('approvalPanel'));
        assert.ok(mockWebviewView.webview.html.includes('chatContainer'));
        assert.ok(postedToWebview.some((m) => m.type === 'approvalsUpdate' && m.approvals.length === 1));

        // Test Diff Display interaction
        assert.ok(messageHandler !== null);
        await (messageHandler as any)({ type: 'openNativeDiff', requestId: 'req-123' });
        const diffCmd = mockState.executedCommands.find((c) => c.command === 'vscode.diff');
        assert.ok(diffCmd, 'Expected vscode.diff command execution');
        assert.equal(diffProvider.provideTextDocumentContent(diffCmd.args[0]), 'x = 1');
        assert.equal(diffProvider.provideTextDocumentContent(diffCmd.args[1]), 'x = 2');

        // Test Approval Resolution
        await (messageHandler as any)({ type: 'resolveApproval', requestId: 'req-123', approved: true });
        assert.equal(resolvedCalls.length, 1);
        assert.equal(resolvedCalls[0].approved, true);
        assert.ok(mockState.infoMessages.some((m) => m.includes('Successfully applied edit')));

        // Test Cancellation
        await (messageHandler as any)({ type: 'stopGeneration' });
        assert.equal(stopAssistantCalled, true);
        assert.ok(postedToWebview.some((m) => m.type === 'streamStopped'));
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('Unified assistant window answers questions and runs actions without a mode switch', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    const postedToWebview: any[] = [];
    const requestedUrls: string[] = [];
    let messageHandler: ((data: any) => Promise<void>) | null = null;
    let assistantResponse = '';

    globalThis.fetch = (async (url: string) => {
        requestedUrls.push(url);
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy', app_name: 'LocalForge-AI', version: '2.0.0', timestamp: '', python_version: '3.13',
                ollama: { connected: true, base_url: 'http://127.0.0.1:11434', active_model: 'qwen2.5-coder:3b', active_model_installed: true }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models')) {
            return new Response(JSON.stringify({ connected: true, active_model: 'qwen2.5-coder:3b', models: [], total_count: 0 }), { status: 200 });
        }
        if (url.endsWith('/api/context/summary')) {
            return new Response(JSON.stringify({ workspace_root: 'c:/dev2', languages: {}, total_files_scanned: 0, frameworks: [], entry_points: [], config_files: [], test_directories: [], structure_tree: '' }), { status: 200 });
        }
        if (url.endsWith('/api/approvals')) {
            return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith('/api/assistant')) {
            return new Response(
                createFakeStream([assistantResponse]),
                { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
            );
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc);
        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => postedToWebview.push(msg),
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };
        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
        await new Promise((r) => setTimeout(r, 30));

        // 1. A question is answered inline
        assistantResponse =
            'event: route\ndata: {"mode":"chat","source":"heuristic"}\n\n' +
            'event: start\ndata: {"model":"qwen2.5-coder:3b"}\n\n' +
            'event: token\ndata: {"token":"The scanner "}\n\n' +
            'event: token\ndata: {"token":"walks the workspace."}\n\n' +
            'event: done\ndata: {"full_text":"The scanner walks the workspace."}\n\n';
        await (messageHandler as any)({ type: 'sendMessage', text: 'What does the scanner do?' });

        assert.ok(requestedUrls.some((u) => u.endsWith('/api/assistant')), 'expected the unified endpoint');
        assert.ok(!requestedUrls.some((u) => u.endsWith('/api/chat')), 'chat endpoint must not be called');
        assert.ok(postedToWebview.some((m) => m.type === 'assistantRoute' && m.mode === 'chat'));
        assert.ok(postedToWebview.some((m) => m.type === 'streamToken' && m.token === 'The scanner '));
        assert.ok(postedToWebview.some((m) => m.type === 'streamDone' && m.fullText === 'The scanner walks the workspace.'));

        // 2. An action request runs the agent in the same window
        postedToWebview.length = 0;
        assistantResponse =
            'event: route\ndata: {"mode":"agent","source":"heuristic"}\n\n' +
            'event: plan\ndata: {"objective":"Add tests"}\n\n' +
            'event: tool_call\ndata: {"iteration":1,"tool":"create_file","arguments":{"path":"test_app.py"}}\n\n' +
            'event: tool_result\ndata: {"iteration":1,"tool":"create_file","success":true,"output":"created"}\n\n' +
            'event: report\ndata: {"summary":"Added tests","files_created":["test_app.py"]}\n\n' +
            'event: done\ndata: {"status":"completed"}\n\n';
        await (messageHandler as any)({ type: 'sendMessage', text: 'Add tests for app.py' });

        assert.ok(postedToWebview.some((m) => m.type === 'assistantRoute' && m.mode === 'agent'));
        assert.ok(postedToWebview.some((m) => m.type === 'agentEvent' && m.eventType === 'plan'));
        assert.ok(postedToWebview.some((m) => m.type === 'agentEvent' && m.eventType === 'report'));
        assert.ok(postedToWebview.some((m) => m.type === 'streamDone'));
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('Sidebar webview HTML has valid inline JS and expected UI controls', () => {
    resetMockState();
    const svc = new BackendService();
    const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc);
    const mockWebviewView: any = {
        webview: {
            options: {},
            html: '',
            postMessage: () => {},
            onDidReceiveMessage: () => {}
        }
    };
    sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
    const html: string = mockWebviewView.webview.html;

    const requiredIds = [
        'statusPill', 'statusText', 'modelSelector', 'refreshBtn',
        'newChatBtn', 'settingsNavBtn', 'workspaceBadge', 'diagnosticsBanner',
        'activityBar', 'chatContainer', 'welcomeCard', 'approvalPanel',
        'promptInput', 'actionBtn', 'clearMemoryBtn', 'settingsView',
        'btnBackToChat', 'btnSaveSettings', 'btnResetSettings'
    ];
    for (const id of requiredIds) {
        assert.ok(html.includes(`id="${id}"`), `Missing webview element #${id}`);
    }

    const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
    assert.ok(scriptMatch && scriptMatch[1], 'Expected inline <script> block');
    // Verify valid JS syntax with no template-literal escaping defects
    assert.doesNotThrow(() => new Function(scriptMatch[1]));
    assert.ok(scriptMatch[1].includes('\\s+'), 'Expected properly escaped whitespace regex in renderMarkdownTextBlock');
    assert.ok(html.includes('granite4.2:3b'), 'Expected granite4.2:3b fallback model in sidebar HTML');

    const v3Ids = [
        'providerSelector', 'usageBadge', 'tabChat', 'tabSwarm', 'tabBoard',
        'swarmView', 'boardView', 'swarmRoster', 'boardFeed', 'slashMenu',
        'set_activeProvider', 'set_deepseekApiKey', 'set_coordinatorModel',
        'set_workerModel', 'set_verifierModel', 'set_swarmMaxWorkers'
    ];
    for (const id of v3Ids) {
        assert.ok(html.includes(`id="${id}"`), `Missing LocalForge 3.0 webview element #${id}`);
    }
});

test('LocalForge 3.0: /swarm SSE events, board posting, worker logs, and cloud model selection', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    const postedToWebview: any[] = [];
    let messageHandler: ((data: any) => Promise<void>) | null = null;
    let boardPostedBody: any = null;
    let modelSelectedBody: any = null;

    globalThis.fetch = (async (url: string, init?: RequestInit) => {
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy', app_name: 'LocalForge-AI', version: '3.0.0', timestamp: '', python_version: '3.13',
                active_provider: 'deepseek', active_model: 'deepseek-chat',
                providers: { deepseek: { configured: true, connected: true } },
                usage: { total_tokens: 150, cost_usd: 0.0002 },
                ollama: { connected: false, base_url: 'http://127.0.0.1:11434', active_model: 'deepseek-chat', active_model_installed: false }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models/catalog')) {
            return new Response(JSON.stringify({
                active_provider: 'deepseek',
                active_model: 'deepseek-chat',
                providers: { deepseek: { configured: true, connected: true } },
                models: [{ name: 'deepseek-chat', provider: 'deepseek', display_name: 'DeepSeek Chat', configured: true, is_active: true }]
            }), { status: 200 });
        }
        if (url.endsWith('/api/models/active')) {
            modelSelectedBody = JSON.parse(init?.body as string);
            return new Response(JSON.stringify({ status: 'success', active_provider: 'gemini', active_model: 'gemini-2.5-flash' }), { status: 200 });
        }
        if (url.endsWith('/api/settings')) {
            return new Response(JSON.stringify({ active_provider: 'deepseek', active_model: 'deepseek-chat', deepseek_api_key_set: true }), { status: 200 });
        }
        if (url.endsWith('/api/context/summary')) {
            return new Response(JSON.stringify({ workspace_root: 'c:/dev2', languages: {}, total_files_scanned: 0, frameworks: [], entry_points: [], config_files: [], test_directories: [], structure_tree: '' }), { status: 200 });
        }
        if (url.includes('/api/context/workspace')) {
            return new Response(JSON.stringify({ status: 'success' }), { status: 200 });
        }
        if (url.endsWith('/api/approvals')) {
            return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith('/api/assistant')) {
            const swarmSse =
                'event: swarm_init\ndata: {"swarm_id":"sw_1","title":"Parallel Build","goal":"Build feature"}\n\n' +
                'event: route\ndata: {"mode":"swarm","source":"slash_command","swarm_id":"sw_1"}\n\n' +
                'event: steps\ndata: {"swarm_id":"sw_1","steps":[{"title":"Create files","status":"in_progress"}]}\n\n' +
                'event: swarm_member\ndata: {"swarm_id":"sw_1","name":"worker-1","role":"Engineer","model":"deepseek-chat","provider":"deepseek","status":"working","workspace_mode":"branch"}\n\n' +
                'event: swarm_board\ndata: {"id":"b1","swarm_id":"sw_1","seq":1,"sender":"worker-1","mentions":["coordinator"],"refs":[],"content":"@coordinator [done] Finished","is_done":true,"created_at":""}\n\n' +
                'event: done\ndata: {"status":"completed","swarm_id":"sw_1","usage":{"total_tokens":320,"cost_usd":0.0005}}\n\n';
            return new Response(createFakeStream([swarmSse]), { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
        }
        if (url.endsWith('/api/swarm/sw_1/board') && init?.method === 'POST') {
            boardPostedBody = JSON.parse(init.body as string);
            return new Response(JSON.stringify({ status: 'posted', message: { seq: 2, sender: 'user', content: boardPostedBody.content } }), { status: 200 });
        }
        if (url.endsWith('/api/swarm/sw_1')) {
            return new Response(JSON.stringify({ swarm: { swarm_id: 'sw_1', title: 'Parallel Build', status: 'completed' }, members: [], board: [{ seq: 2, sender: 'user', content: '@worker-1 check' }] }), { status: 200 });
        }
        if (url.includes('/api/swarm/sw_1/logs')) {
            return new Response(JSON.stringify({ logs: [{ id: 1, member_name: 'worker-1', event_type: 'tool_call', payload: { tool: 'create_file' } }] }), { status: 200 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc);
        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => postedToWebview.push(msg),
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };
        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
        await new Promise((r) => setTimeout(r, 30));

        await (messageHandler as any)({ type: 'sendMessage', text: '/swarm Build feature', model: 'deepseek:deepseek-chat' });
        assert.ok(postedToWebview.some((m) => m.type === 'assistantRoute' && m.mode === 'swarm'));
        assert.ok(postedToWebview.some((m) => m.type === 'agentEvent' && m.eventType === 'swarm_init'));
        assert.ok(postedToWebview.some((m) => m.type === 'agentEvent' && m.eventType === 'swarm_member'));
        assert.ok(postedToWebview.some((m) => m.type === 'agentEvent' && m.eventType === 'swarm_board'));
        assert.ok(postedToWebview.some((m) => m.type === 'usageUpdate' && m.usage.total_tokens === 320));

        await (messageHandler as any)({ type: 'postBoardMessage', content: '@worker-1 check' });
        assert.equal(boardPostedBody.content, '@worker-1 check');
        assert.ok(postedToWebview.some((m) => m.type === 'swarmSnapshot'));

        await (messageHandler as any)({ type: 'loadWorkerLogs', member: 'worker-1' });
        assert.ok(postedToWebview.some((m) => m.type === 'workerLogsLoaded' && m.member === 'worker-1'));

        await (messageHandler as any)({ type: 'selectModel', model: 'gemini:gemini-2.5-flash', provider: 'gemini' });
        assert.equal(modelSelectedBody.model_name, 'gemini:gemini-2.5-flash');
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('Antigravity approval modes (Manual / Auto / Turbo) & visible swarm log drawer', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    let messageHandler: ((data: any) => Promise<void>) | null = null;
    const postedToWebview: any[] = [];
    let patchedSettings: any = null;

    globalThis.fetch = (async (url: string, init?: RequestInit) => {
        if (url.endsWith('/api/settings') && init?.method === 'PATCH') {
            patchedSettings = JSON.parse(init.body as string);
            return new Response(JSON.stringify({ status: 'updated', settings: patchedSettings }), { status: 200 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc);
        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => { postedToWebview.push(msg); },
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };
        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
        await new Promise((r) => setTimeout(r, 20));

        assert.ok(mockWebviewView.webview.html.includes('composerApprovalSeg'));
        assert.ok(mockWebviewView.webview.html.includes('set_approvalMode'));
        assert.ok(mockWebviewView.webview.html.indexOf('swarmLogDrawer') < mockWebviewView.webview.html.indexOf('swarmRoster'));

        await (messageHandler as any)({ type: 'setApprovalMode', approvalMode: 'turbo' });
        assert.equal(patchedSettings.approval_mode, 'turbo');
        assert.ok(postedToWebview.some((m) => m.type === 'settingsLoaded'));
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('Context warning helpers & BackendService streamChat context_warning SSE handling', async () => {
    assert.equal(getModelContextWindow('deepseek', 'deepseek-chat'), 1000000);
    assert.equal(getModelContextWindow('deepseek', 'deepseek:deepseek-reasoner'), 1000000);
    assert.equal(getModelContextWindow('deepseek', 'deepseek-v4', 4096), 1000000);
    assert.equal(getModelContextWindow('gemini', 'gemini-2.5-flash'), 1048576);
    assert.equal(getModelContextWindow('ollama', 'qwen2.5-coder:7b', 4096), 4096);

    assert.equal(computeContextWarning(400000, 1000000, 'deepseek-chat'), null);
    const warn = computeContextWarning(800000, 1000000, 'deepseek-chat');
    assert.ok(warn);
    assert.equal(warn.level, 'warning');
    assert.equal(warn.usage_pct, 80);

    const crit = computeContextWarning(920000, 1000000, 'deepseek-chat');
    assert.ok(crit);
    assert.equal(crit.level, 'critical');
    assert.ok(crit.usage_pct >= 90);

    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async (url: string) => {
        if (url.endsWith('/api/chat')) {
            return new Response(
                createFakeStream([
                    'event: start\ndata: {"model":"deepseek-chat"}\n\n',
                    'event: token\ndata: {"token":"Hi"}\n\n',
                    'event: usage\ndata: {"input_tokens":850000,"output_tokens":120,"total_tokens":850120,"cost_usd":0.01}\n\n',
                    'event: context_warning\ndata: {"level":"warning","input_tokens":850000,"context_window":1000000,"usage_pct":85.0,"model":"deepseek-chat","source":"chat","message":"Context window 85% full — start a new conversation to avoid truncation or loops"}\n\n',
                    'event: done\ndata: {"full_text":"Hi"}\n\n',
                ]),
                { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
            );
        }
        return new Response('', { status: 404 });
    }) as any;

    try {
        const svc = new BackendService();
        let receivedWarning: ContextWarningPayload | null = null;
        let receivedInputTokens = 0;

        await svc.streamChat('sess_ctx', 'Hello', {
            onToken: () => {},
            onUsage: (u) => { receivedInputTokens = u.input_tokens; },
            onContextWarning: (w) => { receivedWarning = w; },
            onDone: () => {},
            onError: (err) => { assert.fail(`Unexpected error: ${err}`); }
        });

        assert.equal(receivedInputTokens, 850000);
        assert.ok(receivedWarning);
        assert.equal((receivedWarning as ContextWarningPayload).level, 'warning');
        assert.equal((receivedWarning as ContextWarningPayload).usage_pct, 85);
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('Sidebar context_warning SSE handling, fallback indicator, and banner UI lifecycle', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    const postedToWebview: any[] = [];
    const deletedUrls: string[] = [];
    let messageHandler: ((data: any) => Promise<void>) | null = null;
    let assistantSsePayload = '';

    globalThis.fetch = (async (url: string, init?: RequestInit) => {
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy', app_name: 'LocalForge-AI', version: '3.0.0', timestamp: '', python_version: '3.13',
                active_provider: 'deepseek', active_model: 'deepseek-chat',
                ollama: { connected: false, base_url: 'http://127.0.0.1:11434', active_model: 'deepseek-chat', active_model_installed: false }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models/catalog')) {
            return new Response(JSON.stringify({ active_provider: 'deepseek', active_model: 'deepseek-chat', providers: {}, models: [] }), { status: 200 });
        }
        if (url.endsWith('/api/settings')) {
            return new Response(JSON.stringify({ active_provider: 'deepseek', active_model: 'deepseek-chat' }), { status: 200 });
        }
        if (url.endsWith('/api/context/summary')) {
            return new Response(JSON.stringify({ workspace_root: 'c:/dev2', languages: {}, total_files_scanned: 0, frameworks: [], entry_points: [], config_files: [], test_directories: [], structure_tree: '' }), { status: 200 });
        }
        if (url.endsWith('/api/approvals')) {
            return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith('/api/assistant')) {
            return new Response(createFakeStream([assistantSsePayload]), { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
        }
        if (url.includes('/api/chat/history') && init?.method === 'DELETE') {
            deletedUrls.push(url);
            return new Response(JSON.stringify({ status: 'cleared' }), { status: 200 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc);
        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => { postedToWebview.push(msg); },
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };
        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
        await new Promise((r) => setTimeout(r, 30));

        const html: string = mockWebviewView.webview.html;
        for (const id of ['contextIndicator', 'contextWarningBanner', 'contextWarningTitle', 'contextWarningStats', 'contextWarningMsg', 'dismissContextWarningBtn', 'startNewConvBannerBtn']) {
            assert.ok(html.includes(`id="${id}"`), `Missing context warning element #${id}`);
        }
        assert.ok(html.includes('Start New Conversation'));
        assert.ok(html.indexOf('id="contextWarningBanner"') < html.indexOf('id="mainFooter"'), 'Banner should sit above the chat input footer');

        // 1. Backend emits explicit event: context_warning
        postedToWebview.length = 0;
        assistantSsePayload =
            'event: start\ndata: {"provider":"deepseek","model":"deepseek-chat"}\n\n' +
            'event: token\ndata: {"token":"Working..."}\n\n' +
            'event: context_warning\ndata: {"level":"warning","input_tokens":850000,"context_window":1000000,"usage_pct":85.0,"model":"deepseek-chat","source":"chat","message":"Context window 85% full — start a new conversation to avoid truncation or loops"}\n\n' +
            'event: done\ndata: {"status":"completed","usage":{"input_tokens":850000,"output_tokens":100,"total_tokens":850100,"cost_usd":0.01}}\n\n';
        await (messageHandler as any)({ type: 'sendMessage', text: 'Analyze this' });

        const cwMsgs = postedToWebview.filter((m) => m.type === 'contextWarning');
        assert.equal(cwMsgs.length, 1, 'Expected single contextWarning without duplicate fallback');
        assert.equal(cwMsgs[0].warning.level, 'warning');
        assert.equal(cwMsgs[0].warning.usage_pct, 85);

        // 2. Single-turn usage >= 90% without explicit context_warning triggers client-side fallback
        postedToWebview.length = 0;
        assistantSsePayload =
            'event: start\ndata: {"provider":"deepseek","model":"deepseek-chat"}\n\n' +
            'event: token\ndata: {"token":"Almost full"}\n\n' +
            'event: done\ndata: {"status":"completed","usage":{"input_tokens":920000,"output_tokens":50,"total_tokens":920050,"cost_usd":0.02}}\n\n';
        await (messageHandler as any)({ type: 'sendMessage', text: 'Summarize' });

        const fallbackCw = postedToWebview.find((m) => m.type === 'contextWarning');
        assert.ok(fallbackCw, 'Expected client-side fallback contextWarning for >=90% single-turn usage');
        assert.equal(fallbackCw.warning.level, 'critical');

        // 3. Multi-step tool loop cumulative usage without context_window does NOT trigger false fallback warning
        postedToWebview.length = 0;
        assistantSsePayload =
            'event: route\ndata: {"mode":"agent","source":"model"}\n\n' +
            'event: tool_call\ndata: {"iteration":1,"tool":"read_file","arguments":{"path":"a.py"}}\n\n' +
            'event: tool_result\ndata: {"iteration":1,"tool":"read_file","success":true,"output":"ok"}\n\n' +
            'event: done\ndata: {"status":"completed","usage":{"input_tokens":920000,"output_tokens":100,"total_tokens":920100,"cost_usd":0.02}}\n\n';
        await (messageHandler as any)({ type: 'sendMessage', text: 'Read a.py' });
        assert.equal(postedToWebview.some((m) => m.type === 'contextWarning'), false);

        // 4. Execute inline webview script against lightweight fake DOM to verify banner render, dismiss, Start New Conversation & /new reset
        const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
        assert.ok(scriptMatch && scriptMatch[1]);
        const elements = new Map<string, any>();
        const makeEl = (id: string) => {
            const listeners: Record<string, Array<(e?: any) => void>> = {};
            const el: any = {
                id,
                value: '',
                innerText: '',
                innerHTML: '',
                title: '',
                style: {},
                className: '',
                dataset: {},
                scrollTop: 0,
                scrollHeight: 0,
                clientHeight: 100,
                classList: {
                    add: (c: string) => {
                        const set = new Set(String(el.className).split(/\s+/).filter(Boolean));
                        set.add(c);
                        el.className = Array.from(set).join(' ');
                    },
                    remove: (c: string) => {
                        const set = new Set(String(el.className).split(/\s+/).filter(Boolean));
                        set.delete(c);
                        el.className = Array.from(set).join(' ');
                    },
                    toggle: (c: string, force?: boolean) => {
                        const has = el.classList.contains(c);
                        const next = force === undefined ? !has : Boolean(force);
                        if (next) el.classList.add(c);
                        else el.classList.remove(c);
                    },
                    contains: (c: string) => String(el.className).split(/\s+/).filter(Boolean).includes(c),
                },
                addEventListener: (ev: string, fn: (e?: any) => void) => {
                    if (!listeners[ev]) listeners[ev] = [];
                    listeners[ev].push(fn);
                },
                click: () => {
                    (listeners['click'] || []).forEach((fn) => fn({ target: el }));
                },
                querySelector: () => null,
                querySelectorAll: () => [],
                appendChild: () => {},
                focus: () => {},
                getAttribute: () => '',
                closest: () => null,
            };
            return el;
        };
        const webviewPostedOut: any[] = [];
        let webviewOnMessage: ((ev: any) => void) | null = null;
        const fakeWindow: any = {
            addEventListener: (ev: string, fn: (e: any) => void) => {
                if (ev === 'message') webviewOnMessage = fn;
            }
        };
        const fakeDoc: any = {
            getElementById: (id: string) => {
                if (!elements.has(id)) elements.set(id, makeEl(id));
                return elements.get(id);
            },
            querySelectorAll: () => [],
            createElement: () => makeEl('dyn'),
        };
        const runner = new Function(
            'window', 'document', 'acquireVsCodeApi', 'setInterval',
            scriptMatch[1]
        );
        runner(
            fakeWindow,
            fakeDoc,
            () => ({ postMessage: (m: any) => webviewPostedOut.push(m) }),
            () => 0
        );
        assert.ok(webviewOnMessage !== null);

        // Send warning (amber)
        (webviewOnMessage as any)({
            data: {
                type: 'contextWarning',
                warning: {
                    level: 'warning',
                    input_tokens: 850000,
                    context_window: 1000000,
                    usage_pct: 85,
                    model: 'deepseek-chat',
                    source: 'chat',
                    message: 'Context window 85% full — start a new conversation to avoid truncation or loops'
                }
            }
        });
        const bannerEl = fakeDoc.getElementById('contextWarningBanner');
        const msgEl = fakeDoc.getElementById('contextWarningMsg');
        const statsEl = fakeDoc.getElementById('contextWarningStats');
        const indicatorEl = fakeDoc.getElementById('contextIndicator');
        assert.ok(bannerEl.classList.contains('active'));
        assert.ok(bannerEl.classList.contains('warning'));
        assert.ok(msgEl.innerText.includes('85% full'));
        assert.ok(statsEl.innerText.includes('85%'));
        assert.equal(indicatorEl.innerText, 'Ctx 85%');

        // Dismiss hides banner
        fakeDoc.getElementById('dismissContextWarningBtn').click();
        assert.equal(bannerEl.classList.contains('active'), false);

        // Escalate to critical (red) shows banner again
        (webviewOnMessage as any)({
            data: {
                type: 'contextWarning',
                warning: {
                    level: 'critical',
                    input_tokens: 916000,
                    context_window: 1000000,
                    usage_pct: 91.6,
                    model: 'deepseek-chat',
                    source: 'chat',
                    message: 'Context window critical'
                }
            }
        });
        assert.ok(bannerEl.classList.contains('active'));
        assert.ok(bannerEl.classList.contains('critical'));
        assert.ok(indicatorEl.classList.contains('critical'));

        // Clicking Start New Conversation hides banner and posts newChat
        webviewPostedOut.length = 0;
        fakeDoc.getElementById('startNewConvBannerBtn').click();
        assert.equal(bannerEl.classList.contains('active'), false);
        assert.ok(webviewPostedOut.some((m) => m.type === 'newChat'));

        // Re-show warning then verify /new via SidebarViewProvider posts clearMessages and clears banner
        (webviewOnMessage as any)({
            data: {
                type: 'contextWarning',
                warning: { level: 'warning', input_tokens: 763000, context_window: 1000000, usage_pct: 76.3, model: 'deepseek-chat', source: 'chat', message: 'Warn' }
            }
        });
        assert.ok(bannerEl.classList.contains('active'));
        postedToWebview.length = 0;
        await (messageHandler as any)({ type: 'sendMessage', text: '/new' });
        assert.ok(deletedUrls.some((u) => u.includes('/api/chat/history')));
        assert.ok(postedToWebview.some((m) => m.type === 'clearMessages'));
        (webviewOnMessage as any)({ data: { type: 'clearMessages' } });
        assert.equal(bannerEl.classList.contains('active'), false);
        assert.equal(indicatorEl.style.display, 'none');
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('BackendService.exportSwarmLogs supports single JSON, single Markdown, split ZIP, and error handling', async () => {
    const originalFetch = globalThis.fetch;
    const requestedUrls: string[] = [];
    const zipBytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00, 0x00, 0x00]);

    globalThis.fetch = (async (url: string) => {
        requestedUrls.push(url);
        if (url.includes('/api/swarm/swarm_abc/logs/export') && url.includes('mode=single') && url.includes('format=json')) {
            return new Response(JSON.stringify({ exported_at: '2026-12-16T00:00:00Z', logs: [] }), {
                status: 200,
                headers: {
                    'Content-Type': 'application/json',
                    'Content-Disposition': 'attachment; filename="swarm_swarm_abc_logs.json"',
                },
            });
        }
        if (url.includes('/api/swarm/swarm_abc/logs/export') && url.includes('mode=single') && url.includes('format=markdown')) {
            return new Response('# Swarm Report\n\nMember: worker-1\n', {
                status: 200,
                headers: {
                    'Content-Type': 'text/markdown; charset=utf-8',
                    // Deliberately omit Content-Disposition to verify clean fallback filename
                },
            });
        }
        if (url.includes('/api/swarm/swarm_abc/logs/export') && url.includes('mode=split')) {
            return new Response(zipBytes, {
                status: 200,
                headers: {
                    'Content-Type': 'application/zip',
                    'Content-Disposition': 'attachment; filename="swarm_swarm_abc_logs.zip"',
                },
            });
        }
        if (url.includes('/api/swarm/missing/logs/export')) {
            return new Response(JSON.stringify({ detail: "Swarm 'missing' not found." }), {
                status: 404,
                headers: { 'Content-Type': 'application/json' },
            });
        }
        return new Response('Not found', { status: 404 });
    }) as any;

    try {
        const svc = new BackendService();

        const jsonRes = await svc.exportSwarmLogs('swarm_abc', { mode: 'single', format: 'json' });
        assert.equal(jsonRes.filename, 'swarm_swarm_abc_logs.json');
        assert.ok(jsonRes.contentType.includes('application/json'));
        assert.ok(new TextDecoder().decode(jsonRes.data).includes('"exported_at"'));

        const mdRes = await svc.exportSwarmLogs('swarm_abc', { mode: 'single', format: 'markdown', member: 'worker-1' });
        assert.equal(mdRes.filename, 'swarm_swarm_abc_logs.md');
        assert.ok(mdRes.contentType.includes('text/markdown'));
        assert.ok(new TextDecoder().decode(mdRes.data).includes('# Swarm Report'));
        assert.ok(requestedUrls.some((u) => u.includes('member=worker-1')));

        const zipRes = await svc.exportSwarmLogs('swarm_abc', { mode: 'split', format: 'json' });
        assert.equal(zipRes.filename, 'swarm_swarm_abc_logs.zip');
        assert.equal(zipRes.contentType, 'application/zip');
        assert.deepEqual(Array.from(zipRes.data), Array.from(zipBytes));

        await assert.rejects(
            () => svc.exportSwarmLogs('missing', { mode: 'single', format: 'json' }),
            /Failed to export swarm logs \(404\): Swarm 'missing' not found\./
        );
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('SidebarViewProvider handles swarm log export UI controls, save dialog, cancellation, and errors', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    const postedToWebview: any[] = [];
    let messageHandler: ((data: any) => Promise<void>) | null = null;
    const zipBytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x01, 0x02]);

    globalThis.fetch = (async (url: string) => {
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy', app_name: 'LocalForge-AI', version: '3.0.0', timestamp: '', python_version: '3.13',
                ollama: { connected: true, base_url: 'http://127.0.0.1:11434', active_model: 'deepseek-chat', active_model_installed: true }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models') || url.endsWith('/api/models/catalog')) {
            return new Response(JSON.stringify({ connected: true, active_model: 'deepseek-chat', models: [], providers: {}, total_count: 0 }), { status: 200 });
        }
        if (url.endsWith('/api/context/summary')) {
            return new Response(JSON.stringify({ workspace_root: 'c:/dev2', languages: {}, total_files_scanned: 0, frameworks: [], entry_points: [], config_files: [], test_directories: [], structure_tree: '' }), { status: 200 });
        }
        if (url.includes('/api/context/workspace')) {
            return new Response(JSON.stringify({ status: 'success' }), { status: 200 });
        }
        if (url.endsWith('/api/approvals')) {
            return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes('/api/swarm?') || url.endsWith('/api/swarm')) {
            return new Response(JSON.stringify({ swarms: [] }), { status: 200 });
        }
        if (url.includes('/api/swarm/swarm_99/logs/export')) {
            if (url.includes('mode=split')) {
                return new Response(zipBytes, {
                    status: 200,
                    headers: {
                        'Content-Type': 'application/zip',
                        'Content-Disposition': 'attachment; filename="swarm_swarm_99_logs.zip"',
                    },
                });
            }
            if (url.includes('format=markdown')) {
                return new Response('# Markdown Export\n', {
                    status: 200,
                    headers: {
                        'Content-Type': 'text/markdown; charset=utf-8',
                        'Content-Disposition': 'attachment; filename="swarm_swarm_99_logs.md"',
                    },
                });
            }
            return new Response('{"logs":[{"id":1}]}', {
                status: 200,
                headers: {
                    'Content-Type': 'application/json',
                    'Content-Disposition': 'attachment; filename="swarm_swarm_99_logs.json"',
                },
            });
        }
        if (url.includes('/api/swarm/swarm_bad/logs/export')) {
            return new Response(JSON.stringify({ detail: 'Swarm not found' }), { status: 404 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc, new DiffContentProvider());
        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => { postedToWebview.push(msg); },
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };

        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
        await new Promise((r) => setTimeout(r, 30));

        // 1. Verify HTML includes export buttons & status element
        assert.ok(mockWebviewView.webview.html.includes('exportSwarmJsonBtn'));
        assert.ok(mockWebviewView.webview.html.includes('exportSwarmMdBtn'));
        assert.ok(mockWebviewView.webview.html.includes('exportSwarmZipBtn'));
        assert.ok(mockWebviewView.webview.html.includes('exportBoardZipBtn'));
        assert.ok(mockWebviewView.webview.html.includes('swarmExportStatus'));

        // 2. Test extension host exportSwarmLogs in single JSON mode
        mockState.saveDialogResult = vscodeMock.Uri.file('c:/dev2/exports/swarm_swarm_99_logs.json');
        postedToWebview.length = 0;
        await (messageHandler as any)({ type: 'exportSwarmLogs', swarmId: 'swarm_99', mode: 'single', format: 'json' });
        assert.equal(mockState.saveDialogCalls.length, 1);
        assert.deepEqual(mockState.saveDialogCalls[0].filters, { JSON: ['json'] });
        assert.equal(mockState.writtenFiles.length, 1);
        assert.equal(mockState.writtenFiles[0].uri.fsPath, 'c:/dev2/exports/swarm_swarm_99_logs.json');
        assert.equal(new TextDecoder().decode(mockState.writtenFiles[0].content), '{"logs":[{"id":1}]}');
        assert.ok(mockState.infoMessages.some((m) => m.includes('Exported swarm logs')));
        assert.ok(postedToWebview.some((m) => m.type === 'swarmLogsExported' && m.ok === true && m.filename === 'swarm_swarm_99_logs.json'));

        // 3. Test split ZIP mode
        mockState.saveDialogResult = vscodeMock.Uri.file('c:/dev2/exports/swarm_swarm_99_logs.zip');
        postedToWebview.length = 0;
        await (messageHandler as any)({ type: 'exportSwarmLogs', swarmId: 'swarm_99', mode: 'split', format: 'json' });
        assert.equal(mockState.saveDialogCalls.length, 2);
        assert.deepEqual(mockState.saveDialogCalls[1].filters, { 'ZIP Archive': ['zip'] });
        assert.equal(mockState.writtenFiles.length, 2);
        assert.deepEqual(Array.from(mockState.writtenFiles[1].content), Array.from(zipBytes));
        assert.ok(postedToWebview.some((m) => m.type === 'swarmLogsExported' && m.ok === true && m.mode === 'split'));

        // 4. Test save dialog cancellation
        mockState.saveDialogResult = undefined;
        postedToWebview.length = 0;
        await (messageHandler as any)({ type: 'exportSwarmLogs', swarmId: 'swarm_99', mode: 'single', format: 'markdown', member: 'worker-1' });
        assert.equal(mockState.saveDialogCalls.length, 3);
        assert.deepEqual(mockState.saveDialogCalls[2].filters, { Markdown: ['md'] });
        assert.equal(mockState.writtenFiles.length, 2);
        assert.ok(postedToWebview.some((m) => m.type === 'swarmLogsExported' && m.ok === false && m.cancelled === true));

        // 5. Test backend error handling
        postedToWebview.length = 0;
        await (messageHandler as any)({ type: 'exportSwarmLogs', swarmId: 'swarm_bad', mode: 'single', format: 'json' });
        assert.ok(mockState.errorMessages.some((m) => m.includes('Failed to export swarm logs')));
        assert.ok(postedToWebview.some((m) => m.type === 'swarmLogsExported' && m.ok === false && String(m.error).includes('Swarm not found')));

        // 6. Execute webview script to verify Swarm header & worker log drawer export buttons
        const scriptMatch = mockWebviewView.webview.html.match(/<script>([\s\S]*?)<\/script>/);
        assert.ok(scriptMatch && scriptMatch[1]);
        const elements = new Map<string, any>();
        const makeEl = (id: string) => {
            const listeners: Record<string, Array<(e?: any) => void>> = {};
            const el: any = {
                id,
                value: '',
                innerText: '',
                innerHTML: '',
                className: '',
                disabled: false,
                style: {},
                dataset: {},
                scrollTop: 0,
                scrollHeight: 0,
                scrollIntoView: () => {},
                classList: {
                    add: (...cls: string[]) => {
                        const set = new Set(String(el.className).split(/\s+/).filter(Boolean));
                        cls.forEach((c) => set.add(c));
                        el.className = Array.from(set).join(' ');
                    },
                    remove: (...cls: string[]) => {
                        const drop = new Set(cls);
                        el.className = String(el.className).split(/\s+/).filter((c) => c && !drop.has(c)).join(' ');
                    },
                    toggle: (c: string, force?: boolean) => {
                        const has = el.classList.contains(c);
                        const next = force === undefined ? !has : Boolean(force);
                        if (next) el.classList.add(c);
                        else el.classList.remove(c);
                    },
                    contains: (c: string) => String(el.className).split(/\s+/).filter(Boolean).includes(c),
                },
                addEventListener: (ev: string, fn: (e?: any) => void) => {
                    if (!listeners[ev]) listeners[ev] = [];
                    listeners[ev].push(fn);
                },
                click: () => {
                    (listeners['click'] || []).forEach((fn) => fn({ target: el }));
                },
                querySelector: () => null,
                querySelectorAll: () => [],
                appendChild: () => {},
                focus: () => {},
                getAttribute: () => '',
                closest: () => null,
            };
            return el;
        };
        const webviewPostedOut: any[] = [];
        let webviewOnMessage: ((ev: any) => void) | null = null;
        const fakeWindow: any = {
            addEventListener: (ev: string, fn: (e: any) => void) => {
                if (ev === 'message') webviewOnMessage = fn;
            }
        };
        const fakeDoc: any = {
            getElementById: (id: string) => {
                if (!elements.has(id)) elements.set(id, makeEl(id));
                return elements.get(id);
            },
            querySelectorAll: () => [],
            createElement: () => makeEl('dyn'),
        };
        const runner = new Function('window', 'document', 'acquireVsCodeApi', 'setInterval', scriptMatch[1]);
        runner(fakeWindow, fakeDoc, () => ({ postMessage: (m: any) => webviewPostedOut.push(m) }), () => 0);

        // Activate swarm via swarmSnapshot
        (webviewOnMessage as any)({
            data: {
                type: 'swarmSnapshot',
                swarm: { swarm_id: 'swarm_99', title: 'Test Swarm', goal: 'Export logs', status: 'completed', steps: [] },
                members: [{ name: 'worker-1', role: 'worker', provider: 'deepseek', model: 'deepseek-chat', workspace_mode: 'branch', status: 'completed' }],
                board: [],
            }
        });
        assert.equal(fakeDoc.getElementById('exportSwarmJsonBtn').disabled, false);
        assert.equal(fakeDoc.getElementById('exportSwarmZipBtn').disabled, false);
        assert.equal(fakeDoc.getElementById('exportBoardZipBtn').disabled, false);

        // Clicking Split (.zip) posts exportSwarmLogs
        webviewPostedOut.length = 0;
        fakeDoc.getElementById('exportSwarmZipBtn').click();
        assert.ok(webviewPostedOut.some((m) => m.type === 'exportSwarmLogs' && m.swarmId === 'swarm_99' && m.mode === 'split'));
        assert.equal(fakeDoc.getElementById('swarmExportStatus').innerText, 'Exporting logs...');

        // Receiving swarmLogsExported updates status & re-enables buttons
        (webviewOnMessage as any)({
            data: { type: 'swarmLogsExported', ok: true, filename: 'swarm_swarm_99_logs.zip' }
        });
        assert.equal(fakeDoc.getElementById('exportSwarmZipBtn').disabled, false);
        assert.equal(fakeDoc.getElementById('swarmExportStatus').innerText, 'Saved swarm_swarm_99_logs.zip');

        // Loading worker logs renders worker-specific export buttons in drawer header
        (webviewOnMessage as any)({
            data: {
                type: 'workerLogsLoaded',
                swarmId: 'swarm_99',
                member: 'worker-1',
                logs: [{ event_type: 'tool_call', payload: { tool: 'read_file', arguments: { path: 'a.py' } } }]
            }
        });
        const drawerHtml = fakeDoc.getElementById('swarmLogDrawer').innerHTML;
        assert.ok(drawerHtml.includes('data-member="worker-1"'));
        assert.ok(drawerHtml.includes('data-mode="split"'));
        assert.ok(drawerHtml.includes('exportSwarmLogsFromBtn(this)'));
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('BackendService.exportSwarmLogs supports filter=important and clearAllMemory clears all memory endpoints gracefully', async () => {
    const originalFetch = globalThis.fetch;
    const requests: Array<{ url: string; method: string }> = [];

    globalThis.fetch = (async (url: string, init?: RequestInit) => {
        const method = (init?.method || 'GET').toUpperCase();
        requests.push({ url, method });

        if (url.includes('/api/swarm/swarm_f/logs/export')) {
            return new Response('{"filter":"important","logs":[]}', {
                status: 200,
                headers: {
                    'Content-Type': 'application/json',
                    // Omit Content-Disposition to verify important_logs fallback filename
                },
            });
        }
        if (url.endsWith('/api/memory/conversations') && method === 'DELETE') {
            return new Response(JSON.stringify({ status: 'cleared' }), { status: 200 });
        }
        if (url.endsWith('/api/memory/project') && method === 'DELETE') {
            return new Response(JSON.stringify({ status: 'cleared' }), { status: 200 });
        }
        if (url.endsWith('/api/memory/tasks') && method === 'DELETE') {
            return new Response('Not Found', { status: 404 });
        }
        if (url.endsWith('/api/memory/episodic') && method === 'DELETE') {
            throw new Error('simulated network failure on episodic');
        }
        return new Response('Not found', { status: 404 });
    }) as any;

    try {
        const svc = new BackendService();

        // Raw export omits filter query param and uses _logs fallback
        const rawRes = await svc.exportSwarmLogs('swarm_f', { mode: 'single', format: 'json' });
        assert.equal(rawRes.filename, 'swarm_swarm_f_logs.json');
        assert.equal(requests[0].url.includes('filter='), false);

        // Important export appends filter=important and uses _important_logs fallback
        const impMdRes = await svc.exportSwarmLogs('swarm_f', { mode: 'single', format: 'markdown', filter: 'important' });
        assert.equal(impMdRes.filename, 'swarm_swarm_f_important_logs.md');
        assert.ok(requests[1].url.includes('filter=important'));

        const impZipRes = await svc.exportSwarmLogs('swarm_f', { mode: 'split', filter: 'important' });
        assert.equal(impZipRes.filename, 'swarm_swarm_f_important_logs.zip');
        assert.ok(requests[2].url.includes('filter=important'));

        // clearAllMemory clears all 4 endpoints and tolerates 404/network error on tasks/episodic
        const cleared = await svc.clearAllMemory();
        assert.equal(cleared, true);
        const deleteUrls = requests.filter((r) => r.method === 'DELETE').map((r) => r.url);
        assert.ok(deleteUrls.some((u) => u.endsWith('/api/memory/conversations')));
        assert.ok(deleteUrls.some((u) => u.endsWith('/api/memory/project')));
        assert.ok(deleteUrls.some((u) => u.endsWith('/api/memory/tasks')));
        assert.ok(deleteUrls.some((u) => u.endsWith('/api/memory/episodic')));
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test('SidebarViewProvider important-only toggle syncs and forwards filter=important during export', async () => {
    resetMockState();
    const originalFetch = globalThis.fetch;
    const postedToWebview: any[] = [];
    const requestedUrls: string[] = [];
    let messageHandler: ((data: any) => Promise<void>) | null = null;

    globalThis.fetch = (async (url: string) => {
        requestedUrls.push(url);
        if (url.endsWith('/health')) {
            return new Response(JSON.stringify({
                status: 'healthy', app_name: 'LocalForge-AI', version: '3.0.0', timestamp: '', python_version: '3.13',
                ollama: { connected: true, base_url: 'http://127.0.0.1:11434', active_model: 'deepseek-chat', active_model_installed: true }
            }), { status: 200 });
        }
        if (url.endsWith('/api/models') || url.endsWith('/api/models/catalog')) {
            return new Response(JSON.stringify({ connected: true, active_model: 'deepseek-chat', models: [], providers: {}, total_count: 0 }), { status: 200 });
        }
        if (url.endsWith('/api/context/summary')) {
            return new Response(JSON.stringify({ workspace_root: 'c:/dev2', languages: {}, total_files_scanned: 0, frameworks: [], entry_points: [], config_files: [], test_directories: [], structure_tree: '' }), { status: 200 });
        }
        if (url.includes('/api/context/workspace')) {
            return new Response(JSON.stringify({ status: 'success' }), { status: 200 });
        }
        if (url.endsWith('/api/approvals')) {
            return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes('/api/swarm?') || url.endsWith('/api/swarm')) {
            return new Response(JSON.stringify({ swarms: [] }), { status: 200 });
        }
        if (url.includes('/api/swarm/swarm_imp/logs/export')) {
            return new Response('{"filter":"important","logs":[]}', {
                status: 200,
                headers: {
                    'Content-Type': 'application/json',
                    'Content-Disposition': 'attachment; filename="swarm_swarm_imp_important_logs.json"',
                },
            });
        }
        return new Response(JSON.stringify({}), { status: 200 });
    }) as any;

    try {
        const svc = new BackendService();
        const sidebar = new SidebarViewProvider(vscodeMock.Uri.file('c:/dev2/extension') as any, svc, new DiffContentProvider());
        const mockWebviewView: any = {
            webview: {
                options: {},
                html: '',
                postMessage: (msg: any) => { postedToWebview.push(msg); },
                onDidReceiveMessage: (cb: any) => { messageHandler = cb; }
            }
        };
        sidebar.resolveWebviewView(mockWebviewView, {} as any, {} as any);
        await new Promise((r) => setTimeout(r, 30));

        const html: string = mockWebviewView.webview.html;
        assert.ok(html.includes('id="exportImportantToggle"'));
        assert.ok(html.includes('id="exportBoardImportantToggle"'));

        // Extension host handles exportSwarmLogs with filter: 'important'
        mockState.saveDialogResult = vscodeMock.Uri.file('c:/dev2/exports/swarm_swarm_imp_important_logs.json');
        postedToWebview.length = 0;
        await (messageHandler as any)({
            type: 'exportSwarmLogs',
            swarmId: 'swarm_imp',
            mode: 'single',
            format: 'json',
            filter: 'important',
        });
        assert.ok(requestedUrls.some((u) => u.includes('/api/swarm/swarm_imp/logs/export') && u.includes('filter=important')));
        assert.ok(postedToWebview.some((m) => m.type === 'swarmLogsExported' && m.ok === true && m.filter === 'important' && m.filename === 'swarm_swarm_imp_important_logs.json'));

        // Webview script toggle synchronization and export postMessage
        const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
        assert.ok(scriptMatch && scriptMatch[1]);
        const elements = new Map<string, any>();
        const makeEl = (id: string) => {
            const listeners: Record<string, Array<(e?: any) => void>> = {};
            const el: any = {
                id,
                value: '',
                checked: false,
                innerText: '',
                innerHTML: '',
                className: '',
                disabled: false,
                style: {},
                dataset: {},
                scrollTop: 0,
                scrollHeight: 0,
                scrollIntoView: () => {},
                classList: {
                    add: (...cls: string[]) => {
                        const set = new Set(String(el.className).split(/\s+/).filter(Boolean));
                        cls.forEach((c) => set.add(c));
                        el.className = Array.from(set).join(' ');
                    },
                    remove: (...cls: string[]) => {
                        const drop = new Set(cls);
                        el.className = String(el.className).split(/\s+/).filter((c) => c && !drop.has(c)).join(' ');
                    },
                    toggle: (c: string, force?: boolean) => {
                        const has = el.classList.contains(c);
                        const next = force === undefined ? !has : Boolean(force);
                        if (next) el.classList.add(c);
                        else el.classList.remove(c);
                    },
                    contains: (c: string) => String(el.className).split(/\s+/).filter(Boolean).includes(c),
                },
                addEventListener: (ev: string, fn: (e?: any) => void) => {
                    if (!listeners[ev]) listeners[ev] = [];
                    listeners[ev].push(fn);
                },
                click: () => {
                    (listeners['click'] || []).forEach((fn) => fn({ target: el }));
                },
                dispatchChange: (nextChecked: boolean) => {
                    el.checked = nextChecked;
                    (listeners['change'] || []).forEach((fn) => fn({ target: el }));
                },
                querySelector: () => null,
                querySelectorAll: () => [],
                appendChild: () => {},
                focus: () => {},
                getAttribute: () => '',
                closest: () => null,
            };
            return el;
        };
        const webviewPostedOut: any[] = [];
        let webviewOnMessage: ((ev: any) => void) | null = null;
        const fakeWindow: any = {
            addEventListener: (ev: string, fn: (e: any) => void) => {
                if (ev === 'message') webviewOnMessage = fn;
            }
        };
        const fakeDoc: any = {
            getElementById: (id: string) => {
                if (!elements.has(id)) elements.set(id, makeEl(id));
                return elements.get(id);
            },
            querySelectorAll: () => [],
            createElement: () => makeEl('dyn'),
        };
        const runner = new Function('window', 'document', 'acquireVsCodeApi', 'setInterval', scriptMatch[1]);
        runner(fakeWindow, fakeDoc, () => ({ postMessage: (m: any) => webviewPostedOut.push(m) }), () => 0);

        (webviewOnMessage as any)({
            data: {
                type: 'swarmSnapshot',
                swarm: { swarm_id: 'swarm_imp', title: 'Imp Swarm', goal: 'Filter logs', status: 'completed', steps: [] },
                members: [],
                board: [],
            }
        });

        // Default unchecked -> filter: 'raw'
        webviewPostedOut.length = 0;
        fakeDoc.getElementById('exportSwarmJsonBtn').click();
        assert.ok(webviewPostedOut.some((m) => m.type === 'exportSwarmLogs' && m.filter === 'raw'));

        // Toggle exportImportantToggle on -> syncs exportBoardImportantToggle and exports filter: 'important'
        fakeDoc.getElementById('exportImportantToggle').dispatchChange(true);
        assert.equal(fakeDoc.getElementById('exportBoardImportantToggle').checked, true);

        webviewPostedOut.length = 0;
        fakeDoc.getElementById('exportBoardMdBtn').click();
        assert.ok(webviewPostedOut.some((m) => m.type === 'exportSwarmLogs' && m.format === 'markdown' && m.filter === 'important'));
    } finally {
        globalThis.fetch = originalFetch;
    }
});
