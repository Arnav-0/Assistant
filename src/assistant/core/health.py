"""Health monitoring with circuit breakers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

import structlog

log = structlog.get_logger()


class ServiceStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    DOWN = "down"
    UNKNOWN = "unknown"


class SystemMode(Enum):
    FULL = "full"
    CLOUD_ONLY = "cloud_only"  # Ollama down
    OFFLINE = "offline"  # No internet, local only
    DEGRADED = "degraded"  # Some services down
    EMERGENCY = "emergency"  # Minimal functionality


@dataclass
class ServiceHealth:
    name: str
    status: ServiceStatus = ServiceStatus.UNKNOWN
    last_check: float = 0
    last_healthy: float = 0
    consecutive_failures: int = 0
    circuit_open: bool = False
    circuit_open_until: float = 0  # monotonic time


CIRCUIT_BREAKER_THRESHOLD = 3  # failures before opening
CIRCUIT_BREAKER_TIMEOUT = 60.0  # seconds before retrying


class HealthMonitor:
    """Monitors service health with circuit breaker pattern."""

    def __init__(self) -> None:
        self.services: dict[str, ServiceHealth] = {
            "redis": ServiceHealth("redis"),
            "ollama": ServiceHealth("ollama"),
            "groq": ServiceHealth("groq"),
            "gemini": ServiceHealth("gemini"),
        }

    def is_circuit_open(self, service_name: str) -> bool:
        """Check if a service's circuit breaker is open (= don't call it)."""
        svc = self.services.get(service_name)
        if not svc or not svc.circuit_open:
            return False
        now = time.monotonic()
        if now > svc.circuit_open_until:
            # Half-open: allow one attempt
            svc.circuit_open = False
            svc.consecutive_failures = 0
            log.info("circuit_half_open", service=service_name)
            return False
        return True

    def record_success(self, service_name: str) -> None:
        svc = self.services.get(service_name)
        if not svc:
            return
        svc.status = ServiceStatus.HEALTHY
        svc.consecutive_failures = 0
        svc.circuit_open = False
        svc.last_healthy = time.monotonic()
        svc.last_check = time.monotonic()

    def record_failure(self, service_name: str) -> None:
        svc = self.services.get(service_name)
        if not svc:
            return
        svc.consecutive_failures += 1
        svc.last_check = time.monotonic()
        svc.status = ServiceStatus.DEGRADED

        if svc.consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD:
            svc.circuit_open = True
            svc.circuit_open_until = time.monotonic() + CIRCUIT_BREAKER_TIMEOUT
            svc.status = ServiceStatus.DOWN
            log.warning(
                "circuit_breaker_opened",
                service=service_name,
                failures=svc.consecutive_failures,
                retry_in_s=CIRCUIT_BREAKER_TIMEOUT,
            )

    def determine_mode(self) -> SystemMode:
        """Determine overall system operating mode."""
        redis = self.services["redis"].status
        ollama = self.services["ollama"].status
        groq = self.services["groq"].status
        gemini = self.services["gemini"].status

        has_cloud = groq == ServiceStatus.HEALTHY or gemini == ServiceStatus.HEALTHY
        has_local = ollama == ServiceStatus.HEALTHY

        if redis == ServiceStatus.DOWN and not has_local and not has_cloud:
            return SystemMode.EMERGENCY
        if not has_local and not has_cloud:
            return SystemMode.EMERGENCY
        if not has_cloud and has_local:
            return SystemMode.OFFLINE
        if not has_local and has_cloud:
            return SystemMode.CLOUD_ONLY
        if redis == ServiceStatus.DOWN:
            return SystemMode.DEGRADED
        return SystemMode.FULL

    def get_status_dict(self) -> dict:
        """Get full status for API response."""
        return {
            "mode": self.determine_mode().value,
            "services": {
                name: {
                    "status": svc.status.value,
                    "circuit_open": svc.circuit_open,
                    "consecutive_failures": svc.consecutive_failures,
                }
                for name, svc in self.services.items()
            },
        }


# Global instance
health_monitor = HealthMonitor()
