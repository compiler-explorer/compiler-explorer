import {defineConfig} from 'vitest/config';

export default defineConfig({
    test: {
        coverage: {
            provider: 'v8',
            reporter: ['text', 'json', 'html'],
        },
        projects: [
            {
                test: {
                    name: 'unit',
                    include: ['test/**/*.ts'],
                    exclude: ['test/_*.ts', 'test/utils.ts'],
                    setupFiles: ['test/_setup-fake-aws.ts', 'test/_setup-log.ts'],
                },
            },
            {
                test: {
                    name: 'frontend unit',
                    include: ['static/tests/**/*.ts'],
                    exclude: ['static/tests/_*.ts'],
                    setupFiles: ['static/tests/_setup-dom.ts'],
                    environment: 'happy-dom',
                    // so that the aliases below apply to its imports
                    server: {deps: {inline: ['monaco-vim']}},
                },
                resolve: {
                    // The same monaco-vim deep import aliases as in webpack.config.esm.ts, and to be removed with them
                    alias: {
                        'monaco-editor/esm/vs/editor/editor.api': 'monaco-editor/editor/editor.api',
                        'monaco-editor/esm/vs/editor/common/commands/shiftCommand':
                            'monaco-editor/editor/common/commands/shiftCommand',
                    },
                },
            },
        ],
    },
});
