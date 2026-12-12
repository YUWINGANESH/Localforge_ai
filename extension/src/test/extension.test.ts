import './vscodeMock';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mockState, resetMockState, vscodeMock } from './vscodeMock';
import { activate } from '../extension';
import { BackendService } from '../services/backendService';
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



