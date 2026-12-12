export type ServiceStatus = "ok" | "down";

export interface ServiceCheck {
  status: ServiceStatus;
  latency_ms: number;
  detail: string;
}

export interface CacheStats {
  available?: boolean;
  enabled?: boolean;
  ttl_seconds?: number;
  hits?: number;
  misses?: number;
  hit_rate?: number;
}

export interface AdminOverview {
  overall: "ok" | "degraded";
  generated_at: string;
  app: {
    name: string;
    version: string;
    environment: string;
    uptime_seconds: number;
  };
  services: Record<string, ServiceCheck>;
  websocket: { connections: number; users: number };
  image_jobs: Record<string, number>;
  cache: CacheStats;
}