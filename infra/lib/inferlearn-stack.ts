import * as fs from 'fs';
import * as path from 'path';
import * as cdk from 'aws-cdk-lib';
import { Construct } from 'constructs';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as events from 'aws-cdk-lib/aws-events';
import * as targets from 'aws-cdk-lib/aws-events-targets';
import * as budgets from 'aws-cdk-lib/aws-budgets';

export interface InferlearnStackProps extends cdk.StackProps {
  instanceType: string;
  rootVolumeGiB: number;
  idleMinutes: number;
  maxUptimeHours: number;
  budgetUsd: number;
  budgetEmail?: string;
}

/** Deep Learning Base AMI: NVIDIA driver, CUDA, Docker + NVIDIA container toolkit. */
const DLAMI_PARAM =
  '/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id';

/**
 * Everything except the GPU instance itself. The instance is short-lived: scripts/up.sh creates
 * it from the launch template defined here, scripts/down.sh syncs results to S3 and terminates it.
 */
export class InferlearnStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props: InferlearnStackProps) {
    super(scope, id, props);
    cdk.Tags.of(this).add('Project', 'inferlearn');

    // --- Network: public subnets only (no NAT Gateway cost), no inbound ports at all.
    const vpc = new ec2.Vpc(this, 'Vpc', {
      ipAddresses: ec2.IpAddresses.cidr('10.42.0.0/16'),
      availabilityZones: ['us-east-1a', 'us-east-1b', 'us-east-1c', 'us-east-1d'], // all offer g6.xlarge
      natGateways: 0,
      subnetConfiguration: [{ name: 'public', subnetType: ec2.SubnetType.PUBLIC, cidrMask: 24 }],
      gatewayEndpoints: { S3: { service: ec2.GatewayVpcEndpointAwsService.S3 } },
    });

    const sg = new ec2.SecurityGroup(this, 'GpuSg', {
      vpc,
      description: 'inferlearn GPU box: no inbound, access via SSM only',
      allowAllOutbound: true,
    });

    // --- Bucket for model weights cache, benchmark results, profiles. Kept if the stack is deleted.
    const bucket = new s3.Bucket(this, 'Bucket', {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      removalPolicy: cdk.RemovalPolicy.RETAIN,
    });

    // --- Instance role: SSM Session Manager + read/write to the bucket.
    const role = new iam.Role(this, 'GpuRole', {
      assumedBy: new iam.ServicePrincipal('ec2.amazonaws.com'),
      managedPolicies: [iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonSSMManagedInstanceCore')],
    });
    bucket.grantReadWrite(role);

    // --- First-boot setup: env vars, idle auto-stop timer, uv.
    const autostop = fs.readFileSync(path.join(__dirname, '../assets/autostop.sh'), 'utf8');
    const userData = ec2.UserData.forLinux();
    userData.addCommands(
      'set -euxo pipefail',
      'mkdir -p /etc/inferlearn',
      `echo "IDLE_MINUTES=${props.idleMinutes}" > /etc/inferlearn/autostop.conf`,
      "cat > /usr/local/bin/inferlearn-autostop <<'AUTOSTOP_EOF'",
      autostop,
      'AUTOSTOP_EOF',
      'chmod +x /usr/local/bin/inferlearn-autostop',
      "cat > /etc/systemd/system/inferlearn-autostop.service <<'EOF'",
      '[Unit]',
      'Description=inferlearn idle auto-stop check',
      '[Service]',
      'Type=oneshot',
      'ExecStart=/usr/local/bin/inferlearn-autostop',
      'EOF',
      "cat > /etc/systemd/system/inferlearn-autostop.timer <<'EOF'",
      '[Unit]',
      'Description=Run inferlearn idle auto-stop check every minute',
      '[Timer]',
      'OnBootSec=2min',
      'OnUnitActiveSec=1min',
      '[Install]',
      'WantedBy=timers.target',
      'EOF',
      'systemctl daemon-reload',
      'systemctl enable --now inferlearn-autostop.timer',
      // Shell environment for the ubuntu user.
      'cat >> /home/ubuntu/.bashrc <<EOF',
      `export INFERLEARN_BUCKET=${bucket.bucketName}`,
      'export HF_HOME=/home/ubuntu/hf-cache',
      'export PATH=/home/ubuntu/.local/bin:\\$PATH',
      'EOF',
      'mkdir -p /home/ubuntu/hf-cache && chown ubuntu:ubuntu /home/ubuntu/hf-cache',
      "sudo -u ubuntu bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'",
      'touch /var/lib/inferlearn-bootstrap-done',
    );

    const launchTemplate = new ec2.LaunchTemplate(this, 'GpuLaunchTemplate', {
      launchTemplateName: 'inferlearn-gpu',
      // Cached in cdk.context.json so a redeploy doesn't silently move to a new AMI.
      machineImage: ec2.MachineImage.fromSsmParameter(DLAMI_PARAM, { cachedInContext: true }),
      instanceType: new ec2.InstanceType(props.instanceType),
      role,
      securityGroup: sg,
      userData,
      requireImdsv2: true,
      instanceInitiatedShutdownBehavior: ec2.InstanceInitiatedShutdownBehavior.STOP,
      blockDevices: [
        {
          deviceName: '/dev/sda1',
          volume: ec2.BlockDeviceVolume.ebs(props.rootVolumeGiB, {
            volumeType: ec2.EbsDeviceVolumeType.GP3,
            encrypted: true,
            deleteOnTermination: true,
          }),
        },
      ],
    });

    // --- Backstop: stop any inferlearn instance running longer than maxUptimeHours.
    const guard = new lambda.Function(this, 'UptimeGuard', {
      runtime: lambda.Runtime.PYTHON_3_13,
      handler: 'uptime_guard.handler',
      code: lambda.Code.fromAsset(path.join(__dirname, '../assets/lambda')),
      timeout: cdk.Duration.seconds(30),
      environment: { MAX_HOURS: String(props.maxUptimeHours) },
    });
    guard.addToRolePolicy(new iam.PolicyStatement({ actions: ['ec2:DescribeInstances'], resources: ['*'] }));
    guard.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['ec2:StopInstances'],
        resources: ['*'],
        conditions: { StringEquals: { 'aws:ResourceTag/Project': 'inferlearn' } },
      }),
    );
    new events.Rule(this, 'UptimeGuardSchedule', {
      schedule: events.Schedule.rate(cdk.Duration.minutes(15)),
      targets: [new targets.LambdaFunction(guard)],
    });

    // --- Monthly cost budget for the whole account (email alerts).
    if (props.budgetEmail) {
      const subscribers = [{ subscriptionType: 'EMAIL', address: props.budgetEmail }];
      new budgets.CfnBudget(this, 'MonthlyBudget', {
        budget: {
          budgetName: 'inferlearn-monthly',
          budgetType: 'COST',
          timeUnit: 'MONTHLY',
          budgetLimit: { amount: props.budgetUsd, unit: 'USD' },
        },
        notificationsWithSubscribers: [
          { notification: { notificationType: 'ACTUAL', comparisonOperator: 'GREATER_THAN', threshold: 50 }, subscribers },
          { notification: { notificationType: 'ACTUAL', comparisonOperator: 'GREATER_THAN', threshold: 80 }, subscribers },
          { notification: { notificationType: 'FORECASTED', comparisonOperator: 'GREATER_THAN', threshold: 100 }, subscribers },
        ],
      });
    } else {
      cdk.Annotations.of(this).addWarning('No budgetEmail given: deploy with -c budgetEmail=you@example.com to get cost alerts.');
    }

    // --- Outputs consumed by scripts/.
    new cdk.CfnOutput(this, 'BucketName', { value: bucket.bucketName });
    new cdk.CfnOutput(this, 'LaunchTemplateId', { value: launchTemplate.launchTemplateId! });
    new cdk.CfnOutput(this, 'SubnetIds', { value: vpc.publicSubnets.map((s) => s.subnetId).join(',') });
  }
}
