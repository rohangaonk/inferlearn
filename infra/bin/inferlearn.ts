#!/usr/bin/env node
import * as cdk from 'aws-cdk-lib';
import { InferlearnStack } from '../lib/inferlearn-stack';

const app = new cdk.App();
const ctx = (key: string) => app.node.tryGetContext(key);

new InferlearnStack(app, 'Inferlearn', {
  env: { account: process.env.CDK_DEFAULT_ACCOUNT, region: 'us-east-1' },
  instanceType: ctx('instanceType'),
  rootVolumeGiB: Number(ctx('rootVolumeGiB')),
  idleMinutes: Number(ctx('idleMinutes')),
  maxUptimeHours: Number(ctx('maxUptimeHours')),
  budgetUsd: Number(ctx('budgetUsd')),
  // Pass at deploy time so it never lands in the repo:  cdk deploy -c budgetEmail=you@example.com
  budgetEmail: ctx('budgetEmail'),
});
