#!/usr/bin/env bash
# Deploy FilingLens to Google Cloud Run: one image, two services (API and UI).
#
#   export GCP_PROJECT=my-project REGION=us-central1
#   export SEC_USER_AGENT="Your Name you@example.com"
#   export DOMAIN=filinglens.example.com      # optional custom domain for the UI
#   ./scripts/deploy_cloudrun.sh
#
# Secrets live in Secret Manager, never in the image or the repo. The script creates them on the
# first run by prompting (input hidden): the OpenAI key, the API keys clients use, and the UI's key.
set -euo pipefail
: "${GCP_PROJECT:?set GCP_PROJECT}"
REGION="${REGION:-us-central1}"
: "${SEC_USER_AGENT:?set SEC_USER_AGENT (name + email, required by SEC EDGAR for ingestion)}"
IMAGE="$REGION-docker.pkg.dev/$GCP_PROJECT/filinglens/app:$(git rev-parse --short HEAD 2>/dev/null || date +%s)"

gcloud config set project "$GCP_PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
gcloud artifacts repositories describe filinglens --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create filinglens --repository-format=docker --location "$REGION"

secret() {  # create a secret from hidden input if it does not exist yet
  if ! gcloud secrets describe "$1" >/dev/null 2>&1; then
    read -r -s -p "$2: " value; echo
    printf '%s' "$value" | gcloud secrets create "$1" --data-file=- --replication-policy=automatic
  fi
}
secret openai-api-key "OpenAI API key"
secret filinglens-api-keys "Comma-separated API keys for FilingLens clients (include the UI key)"
secret filinglens-ui-key "The API key the UI uses (one of the keys above)"
SA="$(gcloud projects describe "$GCP_PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
for s in openai-api-key filinglens-api-keys filinglens-ui-key; do
  gcloud secrets add-iam-policy-binding "$s" --member "serviceAccount:$SA" --role roles/secretmanager.secretAccessor >/dev/null
done
# New projects run Cloud Build as the default compute service account, which needs this role to build and push.
gcloud projects add-iam-policy-binding "$GCP_PROJECT" --member "serviceAccount:$SA" \
  --role roles/cloudbuild.builds.builder --condition=None >/dev/null

[ -d data/index/qdrant ] || { echo "data/index is missing: build the index first (see README)"; exit 1; }
gcloud builds submit --tag "$IMAGE" .

# One instance: the embedded index and the in-process job queue are per-instance. 2 vCPU / 2 GiB
# covers the ONNX reranker. Requests are capped per key by the app's rate limiter.
gcloud run deploy filinglens-api --image "$IMAGE" --region "$REGION" \
  --allow-unauthenticated --memory 2Gi --cpu 2 --min-instances 0 --max-instances 1 --timeout 300 \
  --set-secrets OPENAI_API_KEY=openai-api-key:latest,FILINGLENS_API_KEYS=filinglens-api-keys:latest \
  --set-env-vars "SEC_USER_AGENT=$SEC_USER_AGENT,RATE_LIMIT_PER_HOUR=60,DAILY_BUDGET_USD=${DAILY_BUDGET_USD:-2}"
API_URL="$(gcloud run services describe filinglens-api --region "$REGION" --format='value(status.url)')"

gcloud run deploy filinglens-ui --image "$IMAGE" --region "$REGION" \
  --allow-unauthenticated --memory 1Gi --cpu 1 --max-instances 2 \
  --command streamlit --args "run,src/filinglens/ui.py,--server.port,8080,--server.address,0.0.0.0,--server.headless,true,--client.toolbarMode,viewer" \
  --set-secrets FILINGLENS_API_KEY=filinglens-ui-key:latest --set-env-vars "FILINGLENS_API_URL=$API_URL"

echo "API: $API_URL"
echo "UI:  $(gcloud run services describe filinglens-ui --region "$REGION" --format='value(status.url)')"
if [ -n "${DOMAIN:-}" ]; then
  # Needs the parent domain verified for your Google account first: gcloud domains verify <parent domain>
  gcloud beta run domain-mappings describe --domain "$DOMAIN" --region "$REGION" >/dev/null 2>&1 ||
    gcloud beta run domain-mappings create --service filinglens-ui --domain "$DOMAIN" --region "$REGION"
  echo "In Cloudflare DNS add: CNAME ${DOMAIN%%.*} -> ghs.googlehosted.com, proxy status DNS only (grey cloud)."
  echo "Google then issues the TLS certificate (15-60 minutes). Check: gcloud beta run domain-mappings describe --domain $DOMAIN --region $REGION"
fi
