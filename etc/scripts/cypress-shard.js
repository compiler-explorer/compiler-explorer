#!/usr/bin/env node
// Print the Cypress specs one CI shard should run, as a comma-separated list.
//
// Usage: node ./etc/scripts/cypress-shard.js <shard-index> <shard-count>   (index is 0-based)
//
// Every shard computes the same assignment from the specs on disk, so nothing needs listing in the
// workflow and a new spec is picked up automatically. A spec's weight is its number of `it(` calls:
// each test starts with a full page load, which dominates the run time. Specs are dealt out
// heaviest first, each to the currently lightest shard, so the shards come out roughly even.

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

// The files Cypress's default specPattern for e2e tests would pick up.
const SPEC_RE = /\.cy\.(js|jsx|ts|tsx)$/;

export function findSpecs(dir) {
    return fs
        .readdirSync(dir, {recursive: true, withFileTypes: true})
        .filter(entry => entry.isFile() && SPEC_RE.test(entry.name))
        .map(entry => path.posix.join(...path.relative('.', path.join(entry.parentPath, entry.name)).split(path.sep)))
        .sort();
}

export function specWeight(source) {
    const tests = source.match(/\bit\(/g);
    return Math.max(1, tests ? tests.length : 0);
}

// Returns an array of shardCount arrays of spec names. Every spec lands in exactly one shard.
export function assignShards(specs, shardCount) {
    const shards = Array.from({length: shardCount}, () => ({weight: 0, specs: []}));
    const heaviestFirst = [...specs].sort((a, b) => b.weight - a.weight || (a.name < b.name ? -1 : 1));
    for (const spec of heaviestFirst) {
        // min() returns the first of equally light shards, which keeps the result deterministic.
        const lightest = shards.reduce((best, shard) => (shard.weight < best.weight ? shard : best));
        lightest.weight += spec.weight;
        lightest.specs.push(spec.name);
    }
    return shards.map(shard => shard.specs.sort());
}

function main() {
    const index = Number.parseInt(process.argv[2], 10);
    const count = Number.parseInt(process.argv[3], 10);
    if (!Number.isInteger(index) || !Number.isInteger(count) || count < 1 || index < 0 || index >= count) {
        console.error('usage: cypress-shard.js <shard-index> <shard-count>');
        process.exit(2);
    }
    const specs = findSpecs('cypress/e2e').map(name => ({name, weight: specWeight(fs.readFileSync(name, 'utf8'))}));
    const mine = assignShards(specs, count)[index];
    if (mine.length === 0) {
        // An empty list would make the Cypress action run every spec.
        console.error(`shard ${index} of ${count} has no specs (found ${specs.length})`);
        process.exit(1);
    }
    console.log(mine.join(','));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    main();
}
