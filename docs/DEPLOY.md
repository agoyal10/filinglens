# Deploying FilingLens to Google Cloud Run (from a Mac)

The result is two Cloud Run services built from one image:

- `filinglens-api`: FastAPI, needs an API key.
- `filinglens-ui`: the Streamlit app, served at **https://filinglens.agoyal.dev**.

Secrets live in Google Secret Manager and are never in the repo or the image.

Total time is about 45 minutes, most of it waiting.

**Cost:**
- Cloud Run scales to zero, so an idle app costs about nothing.
- Each question costs about $0.004–0.006 in OpenAI tokens.
- The API stops answering after `DAILY_BUDGET_USD` (default $2) per day, and each key is limited
  to 60 requests per hour.

## 1. Tools (one time)

```bash
brew install --cask google-cloud-sdk
```

```bash
brew install uv
```

```bash
gcloud auth login
```

## 2. Create the Google Cloud project (one time)

```bash
gcloud projects create filinglens-$RANDOM --name="FilingLens"
```

```bash
gcloud projects list
```

Note the project ID it printed, for example `filinglens-12345`. Billing must be linked before
Cloud Run works. Either use the console (Billing → *Link a billing account* → pick the project),
or the CLI:

```bash
gcloud billing accounts list
```

```bash
gcloud billing projects link filinglens-12345 --billing-account=XXXXXX-XXXXXX-XXXXXX
```

## 3. Get the code and build the index locally

```bash
git clone https://github.com/agoyal10/filinglens.git && cd filinglens
```

```bash
cp .env.example .env
```

Edit `.env` and set:

- `OPENAI_API_KEY`: your key
- `SEC_USER_AGENT`: your name and email; the SEC requires a contact

Then:

```bash
make setup
```

```bash
make data index
```

`make data` downloads 18 filings from EDGAR and parses them. `make index` embeds and indexes them,
costing about $0.30 and taking about 10 minutes.

Check it works locally:

```bash
make api
```

Then in a second terminal:

```bash
make ui
```

## 4. Deploy

```bash
export GCP_PROJECT=filinglens-12345 REGION=us-central1 DOMAIN=filinglens.agoyal.dev
```

```bash
export SEC_USER_AGENT="Aman Goyal your-email@example.com"
```

```bash
./scripts/deploy_cloudrun.sh
```

On the first run the script asks for three secrets. Input is hidden.

1. **OpenAI API key:** your key. It goes straight into Secret Manager.
2. **API keys for clients:** make two random keys and enter them comma-separated (`key1,key2`).
   One is for you (curl, demos) and one is for the UI. To generate a key:

   ```bash
   openssl rand -hex 16
   ```

3. **The UI's key:** the second of those two keys.

Cloud Build uploads the folder (about 200 MB, including the index), builds the image and deploys
both services. The script prints both URLs at the end.

## 5. Custom domain on Cloudflare

Google only maps a domain you have proven you own.

1. Verify the domain (one time):

   ```bash
   gcloud domains verify agoyal.dev
   ```

   This opens Google Search Console. Pick *Domain* and copy the `google-site-verification=…` TXT
   record. In **Cloudflare → agoyal.dev → DNS**, add a TXT record named `@` with that value, then
   click *Verify* in Search Console.
2. Re-run `./scripts/deploy_cloudrun.sh`, or run the `domain-mappings create` line it prints.
3. In Cloudflare DNS, add:
   - Type: `CNAME`
   - Name: `filinglens`
   - Target: `ghs.googlehosted.com`
   - **Proxy status: DNS only (grey cloud).**

   With the orange-cloud proxy on, Google cannot issue the certificate.
4. Wait 15–60 minutes for the certificate. Check with:

   ```bash
   gcloud beta run domain-mappings describe --domain filinglens.agoyal.dev --region us-central1
   ```

## 6. Try the API

```bash
API=$(gcloud run services describe filinglens-api --region us-central1 --format='value(status.url)')
```

```bash
curl -s -H "X-API-Key: <your key>" -H "Content-Type: application/json" "$API/ask" -d '{"question":"What was NVIDIA revenue in fiscal 2025?","approach":"agent_sdk"}'
```

```bash
curl -s -H "X-API-Key: <your key>" -X POST -H "Content-Type: application/json" "$API/ingest" -d '{"ticker":"AAPL","fiscal_year":2025}'
```

## Notes and limits

- **One API instance** (`--max-instances 1`): the embedded vector index and the in-process job
  queue live inside the container. A filing ingested through `/ingest` is lost when Cloud Run
  replaces the instance. The multi-process setup with a Qdrant server and an RQ worker is in
  `docker-compose.yml`; in the cloud you would point `QDRANT_URL` at Qdrant Cloud and `REDIS_URL`
  at Memorystore.
- **Logs:** Cloud Run → filinglens-api → Logs. Each answer is one JSON line with approach,
  latency, cost, tool calls and guardrail flags. `GET /metrics` gives p50/p95 latency, mean cost
  and today's spend.
- **Rotating a key:**

  ```bash
  printf '%s' NEWVALUE | gcloud secrets versions add openai-api-key --data-file=-
  ```

  Then redeploy.
