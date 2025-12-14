# AI Service Deployment Guide

## Overview
This AI service predicts diseases from 132 symptoms using a trained MultinomialNB model (92 KB).

**Resource Requirements:**
- RAM: ~250-400 MB
- Disk: ~500-600 MB
- CPU: Minimal (predictions < 10ms)
- Model: 92 KB (ultra-lightweight)

## Railway Deployment (RECOMMENDED)

### Step 1: Push to Railway

1. **Create Railway Account**: https://railway.app
2. **Create New Project**: Click "New Project"
3. **Select Deployment**:
   - Option A: Deploy from GitHub repo
   - Option B: Deploy from local CLI

### Step 2: Configure Service

**Environment Variables (Railway Dashboard):**
```
PORT=5001
PYTHONUNBUFFERED=1
```

**Deploy Command:**
```bash
# Railway auto-detects Python and installs requirements.txt
# Starts with: uvicorn prediction_service:app --host 0.0.0.0 --port $PORT
```

### Step 3: Connect to Backend

**Get Railway Internal URL:**
- Format: `servicename.railway.internal`
- Example: `ai-service.railway.internal`

**Update Backend appsettings.json:**
```json
{
  "MLService": {
    "BaseUrl": "https://your-ai-service.railway.app",
    "TimeoutSeconds": 30
  }
}
```

**For Production (Private Network):**
```json
{
  "MLService": {
    "BaseUrl": "http://ai-service.railway.internal:5001",
    "TimeoutSeconds": 30
  }
}
```

### Step 4: Test Deployment

```bash
# Health check
curl https://your-ai-service.railway.app/

# Get symptoms list
curl https://your-ai-service.railway.app/symptoms

# Test prediction
curl -X POST https://your-ai-service.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"]}'
```

## Alternative: Fly.io Deployment

### Step 1: Install Fly CLI
```bash
curl -L https://fly.io/install.sh | sh
```

### Step 2: Initialize Fly App
```bash
cd Services/ML
fly launch
```

### Step 3: Configure fly.toml
```toml
app = "medipredict-ai"
primary_region = "iad"

[build]
  dockerfile = "Dockerfile"

[env]
  PORT = "5001"

[http_service]
  internal_port = 5001
  force_https = true
  auto_stop_machines = false
  auto_start_machines = true
  min_machines_running = 1

[[vm]]
  cpu_kind = "shared"
  cpus = 1
  memory_mb = 512
```

### Step 4: Deploy
```bash
fly deploy
```

## Cost Comparison

| Platform | Free Tier | Paid Tier | Best For |
|----------|-----------|-----------|----------|
| **Railway** | $5 credit (sleeps) | $20/month (no sleep) | Both backend + AI |
| **Render** | 750 hrs (sleeps) | $7/month | AI only |
| **Fly.io** | 3x256MB VMs | $2-3/month | Always-on free |
| **PythonAnywhere** | Limited CPU | $5/month | Python-only |

## Production Checklist

- [ ] Set CORS allowed origins to backend URL only
- [ ] Use Railway private networking for backend ↔ AI communication
- [ ] Enable health checks in Railway
- [ ] Set up monitoring/alerts
- [ ] Configure auto-scaling (if using Fly.io)
- [ ] Update backend appsettings.json with production ML service URL
- [ ] Test predictions from backend
- [ ] Monitor response times (should be < 50ms)
- [ ] Set up logging for prediction requests

## Monitoring

**Railway Dashboard:**
- View logs in real-time
- Monitor memory/CPU usage
- Check deployment status

**Custom Monitoring:**
```python
# Add to prediction_service.py
import time
from prometheus_client import Counter, Histogram

prediction_counter = Counter('predictions_total', 'Total predictions')
prediction_duration = Histogram('prediction_duration_seconds', 'Prediction duration')

@app.post("/predict")
async def predict_disease(request: PredictionRequest):
    start_time = time.time()
    prediction_counter.inc()
    
    # ... existing code ...
    
    duration = time.time() - start_time
    prediction_duration.observe(duration)
    return response
```

## Troubleshooting

**Model Not Loading:**
- Ensure `Models/trained_model` is in repository
- Check file size (should be ~92 KB)
- Verify scikit-learn version matches training version

**Out of Memory:**
- Current usage: ~250-400 MB (very safe)
- If issues occur, upgrade to 1 GB RAM plan

**Slow Predictions:**
- Should be < 10ms for MultinomialNB
- Check network latency between services
- Use Railway private networking for < 5ms latency

**Cold Starts:**
- Railway Hobby: Add cron job to ping every 10 minutes
- Railway Pro: No cold starts
- Fly.io: Set `auto_start_machines = true`

## Security

- ✅ Don't expose ML service publicly (use private networking)
- ✅ Only backend should call ML service
- ✅ CORS restricted to backend URL only
- ✅ No authentication needed (internal service)
- ✅ Railway private network is encrypted

## Scaling

**Current Capacity:**
- Single instance: ~1000 requests/second
- Your use case: ~10-50 requests/day
- **Conclusion**: No scaling needed, single instance is overkill

**If needed:**
- Railway: Increase RAM to 1-2 GB
- Fly.io: Scale horizontally (multiple regions)
