declare namespace Cloudflare {
  interface Env {
    DB?: D1Database;
    BUCKET?: R2Bucket;
    ASSETS: Fetcher;
    INFERENCE_WORKER_KEY?: string;
    LOCAL_ANALYSIS_PREVIEW?: string;
    SITE_PUBLIC_ORIGIN?: string;
  }
}
