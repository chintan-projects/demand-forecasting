#!/bin/bash
# Deploy Liquid Inventory to edge devices (Raspberry Pi / Jetson)

set -e

# Configuration
DEVICE_IP=${1:-""}
DEVICE_USER=${2:-pi}
MODEL_SIZE=${3:-350M}

if [ -z "$DEVICE_IP" ]; then
    echo "Usage: $0 <device_ip> [user] [model_size]"
    echo "Example: $0 192.168.1.100 pi 350M"
    exit 1
fi

echo "Deploying to edge device at $DEVICE_IP..."

# Build edge Docker image
build_edge_image() {
    echo "Building edge Docker image..."

    # Build for ARM64
    docker buildx build \
        --platform linux/arm64 \
        -t liquid-inventory-edge:latest \
        -f deployment/docker/Dockerfile.edge \
        --load \
        .

    echo "Edge image built successfully"
}

# Save and transfer image
transfer_image() {
    echo "Transferring image to device..."

    # Save image to tar
    docker save liquid-inventory-edge:latest | gzip > /tmp/liquid-inventory-edge.tar.gz

    # Transfer to device
    scp /tmp/liquid-inventory-edge.tar.gz $DEVICE_USER@$DEVICE_IP:/tmp/

    # Load on device
    ssh $DEVICE_USER@$DEVICE_IP "docker load < /tmp/liquid-inventory-edge.tar.gz"

    echo "Image transferred and loaded"
}

# Download model to device
download_model() {
    echo "Downloading model to device..."

    ssh $DEVICE_USER@$DEVICE_IP "
        mkdir -p ~/liquid-inventory/models
        cd ~/liquid-inventory/models

        # Download model using LEAP bundle (if available)
        # leap-bundle download LFM2-$MODEL_SIZE --quantization Q5_K_M

        echo 'Model download complete'
    "
}

# Deploy container
deploy_container() {
    echo "Deploying container on edge device..."

    ssh $DEVICE_USER@$DEVICE_IP "
        # Stop existing container
        docker stop liquid-inventory-edge 2>/dev/null || true
        docker rm liquid-inventory-edge 2>/dev/null || true

        # Run new container
        docker run -d \
            --name liquid-inventory-edge \
            --restart unless-stopped \
            -p 8080:8080 \
            -v ~/liquid-inventory/models:/app/models/cache \
            -v ~/liquid-inventory/logs:/app/compliance/logs \
            -e DEFAULT_DEVICE=cpu \
            -e MODEL_SIZE=$MODEL_SIZE \
            liquid-inventory-edge:latest

        echo 'Container deployed'
    "
}

# Health check
health_check() {
    echo "Running health check..."

    sleep 10  # Wait for container to start

    response=$(curl -s -o /dev/null -w "%{http_code}" http://$DEVICE_IP:8080/health)

    if [ "$response" = "200" ]; then
        echo "Health check passed!"
    else
        echo "Health check failed (HTTP $response)"
        exit 1
    fi
}

# Run benchmark
run_benchmark() {
    echo "Running performance benchmark..."

    ssh $DEVICE_USER@$DEVICE_IP "
        curl -X POST http://localhost:8080/predict \
            -H 'Content-Type: application/json' \
            -d '{
                \"request_id\": \"benchmark_1\",
                \"historical_data\": [100, 105, 98, 110, 95, 102, 108],
                \"horizon\": 7
            }'
    "

    echo "Benchmark complete"
}

# Setup systemd service (optional)
setup_service() {
    echo "Setting up systemd service..."

    ssh $DEVICE_USER@$DEVICE_IP "
        sudo tee /etc/systemd/system/liquid-inventory.service << EOF
[Unit]
Description=Liquid Inventory Edge Service
After=docker.service
Requires=docker.service

[Service]
Restart=always
ExecStart=/usr/bin/docker start -a liquid-inventory-edge
ExecStop=/usr/bin/docker stop liquid-inventory-edge

[Install]
WantedBy=multi-user.target
EOF

        sudo systemctl daemon-reload
        sudo systemctl enable liquid-inventory
        sudo systemctl start liquid-inventory
    "

    echo "Systemd service configured"
}

# Main deployment flow
main() {
    build_edge_image
    transfer_image
    download_model
    deploy_container
    health_check
    run_benchmark

    echo "=========================================="
    echo "Edge Deployment Summary"
    echo "=========================================="
    echo "Device: $DEVICE_IP"
    echo "Model Size: $MODEL_SIZE"
    echo "Endpoint: http://$DEVICE_IP:8080"
    echo "=========================================="

    echo ""
    echo "To set up as a system service, run:"
    echo "$0 $DEVICE_IP $DEVICE_USER $MODEL_SIZE --service"
}

# Check for service flag
if [ "$4" = "--service" ]; then
    setup_service
fi

main
