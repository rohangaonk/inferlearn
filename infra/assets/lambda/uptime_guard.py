"""Backstop for the on-instance idle check: stop any Project=inferlearn instance
that has been running longer than MAX_HOURS since its last start.
Tag an instance inferlearn:keepalive=true to exempt it (e.g. an overnight benchmark)."""
import datetime
import os

import boto3

ec2 = boto3.client("ec2")
MAX_HOURS = float(os.environ["MAX_HOURS"])


def handler(event, context):
    now = datetime.datetime.now(datetime.timezone.utc)
    pages = ec2.get_paginator("describe_instances").paginate(
        Filters=[
            {"Name": "tag:Project", "Values": ["inferlearn"]},
            {"Name": "instance-state-name", "Values": ["running"]},
        ]
    )
    stopped = []
    for page in pages:
        for res in page["Reservations"]:
            for inst in res["Instances"]:
                tags = {t["Key"]: t["Value"] for t in inst.get("Tags", [])}
                if tags.get("inferlearn:keepalive") == "true":
                    continue
                hours = (now - inst["LaunchTime"]).total_seconds() / 3600
                if hours > MAX_HOURS:
                    ec2.stop_instances(InstanceIds=[inst["InstanceId"]])
                    stopped.append(inst["InstanceId"])
    print({"stopped": stopped})
    return {"stopped": stopped}
