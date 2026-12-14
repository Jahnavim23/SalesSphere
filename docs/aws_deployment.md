# SalesSphere — AWS S3 & EC2 Deployment Guide

> **Important Distinction**:
> - **LOCAL Mode (`STORAGE_BACKEND=local`)**: Stores datasets, Joblib models, and JSON reports on local disk (`data/`, `artifacts/`).
> - **MOCK S3 Mode (`STORAGE_BACKEND=mock_s3`)**: Implemented and tested using **Moto** (`moto.mock_aws`) in `storage.py` and `tests/test_s3_simulation.py` (7 integration tests covering simulated bucket creation, dataset/model/report round-trips, SHA-256 integrity verification, error handling, and local fallback) without contacting real AWS.
> - **LIVE AWS S3 Deployment (`STORAGE_BACKEND=s3`)**: Not executed in this workspace; no AWS account or billable resources were provisioned.

---

## 1. Private S3 Configuration & Least-Privilege IAM Policy
1. Create a private S3 bucket (e.g., `salessphere-artifacts-<account-id>`) in `ap-south-1` with **Block Public Access** enabled and **SSE-S3** default encryption.
2. Attach a least-privilege IAM Role to the EC2 instance (never embed `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY` in code or images):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ],
      "Resource": [
        "arn:aws:s3:::YOUR_BUCKET_NAME",
        "arn:aws:s3:::YOUR_BUCKET_NAME/*"
      ]
    }
  ]
}
```

---

## 2. EC2 Docker Deployment Steps
1. Launch an Amazon Linux 2023 or Ubuntu 22.04 `t3.small` (or `t2.micro` Free Tier) EC2 instance with the IAM Instance Profile attached.
2. Restrict Security Group inbound rules:
   - Port `22` (SSH) restricted to your own `/32` IP address.
   - Port `8501` (Streamlit) restricted to your `/32` IP address (or fronted by an HTTPS ALB with authentication).
   - Do **not** expose port `8000` publicly; Streamlit communicates with FastAPI over the internal Docker bridge network (`http://api:8000`).
3. Install Docker & Docker Compose plugin on the EC2 host, clone the repository, and create `.env`:
   ```env
   STORAGE_BACKEND=s3
   AWS_REGION=ap-south-1
   AWS_S3_BUCKET=YOUR_BUCKET_NAME
   ```
4. Launch containers:
   ```bash
   docker compose up -d --build
   ```

---

## 3. Billing Precautions & Resource Cleanup
- Set an **AWS Budgets** zero/low-threshold billing alert before launching EC2 or S3 resources.
- Stop or terminate the EC2 instance (`aws ec2 terminate-instances`) and empty/delete the S3 bucket when demonstration is complete so no ongoing compute or EBS charges accrue.
