#!/bin/bash

# Docker 환경 설정 및 실행 스크립트

set -e

echo "=== YOLO Unknown Synth Docker Setup ==="

# Docker 및 NVIDIA Container Toolkit 확인
check_docker() {
    if ! command -v docker &> /dev/null; then
        echo "Error: Docker is not installed. Please install Docker first."
        echo "Visit: https://docs.docker.com/get-docker/"
        exit 1
    fi
    
    if ! docker info &> /dev/null; then
        echo "Error: Docker daemon is not running. Please start Docker."
        exit 1
    fi
    
    echo "✓ Docker is available"
}

check_nvidia_docker() {
    if ! docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
        echo "Warning: NVIDIA Container Toolkit may not be properly installed."
        echo "GPU support might not work. Install it from:"
        echo "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
        echo ""
        read -p "Continue anyway? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        echo "✓ NVIDIA Container Toolkit is available"
    fi
}

# 함수들
build_image() {
    echo "Building Docker image..."
    CUDA_VERSION_ARG=${CUDA_VERSION_ARG:-12.1.1}
    PYTORCH_CUDA_TAG_ARG=${PYTORCH_CUDA_TAG_ARG:-cu121}
    echo "Using CUDA_VERSION=${CUDA_VERSION_ARG}, PYTORCH_CUDA_TAG=${PYTORCH_CUDA_TAG_ARG}"
    DOCKER_BUILDKIT=1 docker-compose build --build-arg CUDA_VERSION=${CUDA_VERSION_ARG} --build-arg PYTORCH_CUDA_TAG=${PYTORCH_CUDA_TAG_ARG} yolo-synth
    echo "✓ Docker image built successfully"
}

start_container() {
    echo "Starting container..."
    docker-compose up -d yolo-synth
    echo "✓ Container started"
}

show_status() {
    echo ""
    echo "=== Container Status ==="
    docker-compose ps
    echo ""
}

show_usage() {
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  build     - Build Docker image"
    echo "  start     - Start container"
    echo "  stop      - Stop container"
    echo "  restart   - Restart container"
    echo "  shell     - Open shell in container"
    echo "  logs      - Show container logs"
    echo "  status    - Show container status"
    echo "  jupyter   - Start Jupyter Lab service"
    echo "  tensorboard - Start TensorBoard service"
    echo "  clean     - Clean up containers and images"
    echo "  setup     - Full setup (build + start)"
    echo ""
    echo "Examples:"
    echo "  $0 setup                    # Initial setup"
    echo "  $0 shell                    # Enter container"
    echo "  $0 jupyter                  # Start Jupyter (access at http://localhost:8889)"
    echo "  $0 tensorboard              # Start TensorBoard (access at http://localhost:6007)"
}

# 메인 로직
case "${1:-setup}" in
    "build")
        check_docker
        build_image
        ;;
    
    "start")
        check_docker
        start_container
        show_status
        ;;
    
    "stop")
        echo "Stopping containers..."
        docker-compose down
        echo "✓ Containers stopped"
        ;;
    
    "restart")
        echo "Restarting containers..."
        docker-compose restart yolo-synth
        show_status
        ;;
    
    "shell")
        echo "Opening shell in container..."
        docker-compose exec yolo-synth /bin/bash
        ;;
    
    "logs")
        echo "Showing container logs..."
        docker-compose logs -f yolo-synth
        ;;
    
    "status")
        show_status
        ;;
    
    "jupyter")
        check_docker
        echo "Starting Jupyter Lab service..."
        docker-compose --profile jupyter up -d jupyter
        echo "✓ Jupyter Lab started"
        echo "Access at: http://localhost:8889"
        ;;
    
    "tensorboard")
        check_docker
        echo "Starting TensorBoard service..."
        docker-compose --profile tensorboard up -d tensorboard
        echo "✓ TensorBoard started"
        echo "Access at: http://localhost:6007"
        ;;
    
    "clean")
        echo "Cleaning up containers and images..."
        docker-compose down -v
        docker system prune -f
        echo "✓ Cleanup completed"
        ;;
    
    "setup")
        check_docker
        check_nvidia_docker
        
        echo ""
        echo "=== Full Setup ==="
        
        # 데이터 디렉토리 생성
        echo "Creating data directories..."
        mkdir -p data/backgrounds data/roi_masks data/yolo/{images,labels}/{train,val} runs
        
        # 이미지 빌드 (환경변수로 CUDA 버전 지정 가능)
        # 예) CUDA_VERSION_ARG=12.9.0 PYTORCH_CUDA_TAG_ARG=cu129 ./scripts/docker-setup.sh setup
        build_image
        
        # 컨테이너 시작
        start_container
        
        # 상태 확인
        show_status
        
        echo ""
        echo "=== Setup Complete! ==="
        echo ""
        echo "Next steps:"
        echo "1. Place your railway background images in: ./data/backgrounds/"
        echo "2. (Optional) Place ROI masks in: ./data/roi_masks/"
        echo "3. Update prompts in: ./data/prompts.txt"
        echo "4. Enter container: $0 shell"
        echo "5. Generate dataset: ./scripts/gen_dataset.sh"
        echo ""
        echo "Additional services:"
        echo "- Jupyter Lab: $0 jupyter (http://localhost:8889)"
        echo "- TensorBoard: $0 tensorboard (http://localhost:6007)"
        ;;
    
    "help"|"-h"|"--help")
        show_usage
        ;;
    
    *)
        echo "Unknown command: $1"
        echo ""
        show_usage
        exit 1
        ;;
esac