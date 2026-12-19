import {defineConfig} from 'cypress';

export default defineConfig({
    viewportWidth: 1280,
    viewportHeight: 1024,
    e2e: {
        baseUrl: process.env.CYPRESS_BASE_URL || 'https://godbolt.org',
        specPattern: 'cypress/live/**/*.cy.ts',
        supportFile: 'cypress/support/e2e.ts',
    },
});
