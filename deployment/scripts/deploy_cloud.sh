#!/bin/bash
# Deploy Liquid Inventory to cloud infrastructure

set -e

# Configuration
ENVIRONMENT=${1:-staging}
CLOUD_PROVIDER=${2:-aws}
IMAGE_TAG=${3:-latest}

echo "Deploying to $CLOUD_PROVIDER ($ENVIRONMENT)..."

# Build and push Docker images
build_images() {
    echo "Building Docker images..."

    docker build -t liquid-inventory-api:$IMAGE_TAG \
        -f deployment/docker/Dockerfile.api .

    docker build -t liquid-inventory-demo:$IMAGE_TAG \
        -f deployment/docker/Dockerfile.demo .

    echo "Images built successfully"
}

# Push to container registry
push_images() {
    case $CLOUD_PROVIDER in
        aws)
            REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
            aws ecr get-login-password | docker login --username AWS --password-stdin $REGISTRY
            ;;
        gcp)
            REGISTRY="gcr.io/${GCP_PROJECT_ID}"
            gcloud auth configure-docker
            ;;
        azure)
            REGISTRY="${AZURE_REGISTRY_NAME}.azurecr.io"
            az acr login --name $AZURE_REGISTRY_NAME
            ;;
    esac

    docker tag liquid-inventory-api:$IMAGE_TAG $REGISTRY/liquid-inventory-api:$IMAGE_TAG
    docker tag liquid-inventory-demo:$IMAGE_TAG $REGISTRY/liquid-inventory-demo:$IMAGE_TAG

    docker push $REGISTRY/liquid-inventory-api:$IMAGE_TAG
    docker push $REGISTRY/liquid-inventory-demo:$IMAGE_TAG

    echo "Images pushed to $REGISTRY"
}

# Deploy with Terraform
deploy_terraform() {
    echo "Deploying infrastructure with Terraform..."

    cd deployment/terraform/$CLOUD_PROVIDER

    terraform init
    terraform workspace select $ENVIRONMENT || terraform workspace new $ENVIRONMENT

    terraform plan \
        -var="environment=$ENVIRONMENT" \
        -var="image_tag=$IMAGE_TAG" \
        -out=tfplan

    echo "Review the plan above. Type 'yes' to apply:"
    read -r confirmation

    if [ "$confirmation" = "yes" ]; then
        terraform apply tfplan
        echo "Deployment complete!"
    else
        echo "Deployment cancelled"
        exit 1
    fi
}

# Health check
health_check() {
    echo "Running health checks..."

    API_URL=$(terraform output -raw api_url)
    DEMO_URL=$(terraform output -raw demo_url)

    echo "Checking API health at $API_URL..."
    curl -f "$API_URL/health" || { echo "API health check failed"; exit 1; }

    echo "Checking Demo health at $DEMO_URL..."
    curl -f "$DEMO_URL/_stcore/health" || { echo "Demo health check failed"; exit 1; }

    echo "All health checks passed!"
}

# Main deployment flow
main() {
    build_images
    push_images
    deploy_terraform
    health_check

    echo "=========================================="
    echo "Deployment Summary"
    echo "=========================================="
    echo "Environment: $ENVIRONMENT"
    echo "Cloud Provider: $CLOUD_PROVIDER"
    echo "Image Tag: $IMAGE_TAG"
    echo "API URL: $(terraform output -raw api_url)"
    echo "Demo URL: $(terraform output -raw demo_url)"
    echo "=========================================="
}

main
