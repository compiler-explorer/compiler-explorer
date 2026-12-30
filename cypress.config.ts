import {defineConfig} from 'cypress';

import {CAPABILITY_MODE_EXPOSE_KEY, resolveCapabilityMode} from './cypress/support/capability-policy.js';

export default defineConfig({
    viewportWidth: 1280,
    viewportHeight: 1024,
    expose: {
        [CAPABILITY_MODE_EXPOSE_KEY]: resolveCapabilityMode({
            env: process.env,
            platform: process.platform,
        }),
    },
    e2e: {
        baseUrl: 'http://127.0.0.1:10240/',
        supportFile: 'cypress/support/e2e.ts',
    },
});
