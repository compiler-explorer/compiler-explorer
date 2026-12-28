import {defineConfig} from 'cypress';

import {CAPABILITY_MODE_EXPOSE_KEY, resolveCapabilityMode} from './cypress/support/capability-policy.js';

export default defineConfig({
    viewportWidth: 1280,
    viewportHeight: 1024,
    expose: {
        [CAPABILITY_MODE_EXPOSE_KEY]: resolveCapabilityMode({
            env: process.env,
            platform: process.platform,
            defaultLocalMode: 'allow-skip',
        }),
    },
    e2e: {
        baseUrl: process.env.CYPRESS_BASE_URL || 'https://godbolt.org',
        specPattern: 'cypress/live/**/*.cy.ts',
        supportFile: 'cypress/support/e2e.ts',
    },
});
