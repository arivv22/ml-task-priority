from prometheus_client import Counter, Histogram

# total request per endpoint & status
REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "http_status"]
)

# latency histogram (ms)
REQUEST_LATENCY = Histogram(
    "api_request_latency_ms",
    "API request latency in milliseconds",
    ["endpoint"],
    buckets=(5, 10, 25, 50, 100, 250, 500, 1000)
)
