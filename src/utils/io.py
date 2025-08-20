"""
입출력 및 유틸리티 함수들
"""

import os
import json
import logging
import time
from typing import Dict, Any, Optional
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> None:
    """
    로깅을 설정합니다.
    
    Args:
        level: 로깅 레벨 (DEBUG, INFO, WARNING, ERROR)
        log_file: 로그 파일 경로 (None이면 콘솔만)
        format_string: 로그 포맷 문자열
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # 기본 로깅 설정
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=[]
    )
    
    # 콘솔 핸들러
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    console_formatter = logging.Formatter(format_string)
    console_handler.setFormatter(console_formatter)
    
    # 루트 로거에 핸들러 추가
    root_logger = logging.getLogger()
    root_logger.handlers = []  # 기존 핸들러 제거
    root_logger.addHandler(console_handler)
    
    # 파일 핸들러 (옵션)
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_formatter = logging.Formatter(format_string)
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)


def save_metadata(
    metadata: Dict[str, Any],
    output_path: str,
    append: bool = True
) -> None:
    """
    메타데이터를 JSON Lines 형식으로 저장합니다.
    
    Args:
        metadata: 저장할 메타데이터 딕셔너리
        output_path: 출력 파일 경로
        append: 기존 파일에 추가할지 여부
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    mode = 'a' if append else 'w'
    with open(output_path, mode, encoding='utf-8') as f:
        f.write(json.dumps(metadata, ensure_ascii=False) + '\n')


def load_metadata(metadata_path: str) -> list:
    """
    JSON Lines 형식의 메타데이터를 로드합니다.
    
    Args:
        metadata_path: 메타데이터 파일 경로
        
    Returns:
        메타데이터 리스트
    """
    metadata_list = []
    
    if not os.path.exists(metadata_path):
        return metadata_list
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    metadata_list.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logging.warning(f"Failed to parse metadata line: {line} - {e}")
    
    return metadata_list


def ensure_directory(path: str) -> None:
    """
    디렉토리가 존재하지 않으면 생성합니다.
    
    Args:
        path: 디렉토리 경로
    """
    os.makedirs(path, exist_ok=True)


def get_file_list(
    directory: str,
    extensions: list = None,
    recursive: bool = False
) -> list:
    """
    디렉토리에서 특정 확장자의 파일 목록을 가져옵니다.
    
    Args:
        directory: 검색할 디렉토리
        extensions: 파일 확장자 리스트 (예: ['.jpg', '.png'])
        recursive: 하위 디렉토리도 검색할지 여부
        
    Returns:
        파일 경로 리스트
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    directory_path = Path(directory)
    if not directory_path.exists():
        return []
    
    files = []
    
    if recursive:
        for ext in extensions:
            files.extend(directory_path.rglob(f'*{ext}'))
            files.extend(directory_path.rglob(f'*{ext.upper()}'))
    else:
        for ext in extensions:
            files.extend(directory_path.glob(f'*{ext}'))
            files.extend(directory_path.glob(f'*{ext.upper()}'))
    
    return [str(f) for f in files]


def create_safe_filename(filename: str, max_length: int = 255) -> str:
    """
    안전한 파일명을 생성합니다.
    
    Args:
        filename: 원본 파일명
        max_length: 최대 길이
        
    Returns:
        안전한 파일명
    """
    # 위험한 문자 제거
    unsafe_chars = '<>:"/\\|?*'
    safe_filename = ''.join(c for c in filename if c not in unsafe_chars)
    
    # 길이 제한
    if len(safe_filename) > max_length:
        name, ext = os.path.splitext(safe_filename)
        safe_filename = name[:max_length - len(ext)] + ext
    
    return safe_filename


def format_time_duration(seconds: float) -> str:
    """
    초 단위 시간을 읽기 쉬운 형식으로 변환합니다.
    
    Args:
        seconds: 초 단위 시간
        
    Returns:
        포맷된 시간 문자열
    """
    if seconds < 60:
        return f"{seconds:.1f}초"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}분 {secs:.1f}초"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}시간 {minutes}분 {secs:.1f}초"


def get_file_size_mb(file_path: str) -> float:
    """
    파일 크기를 MB 단위로 반환합니다.
    
    Args:
        file_path: 파일 경로
        
    Returns:
        파일 크기 (MB)
    """
    if not os.path.exists(file_path):
        return 0.0
    
    size_bytes = os.path.getsize(file_path)
    return size_bytes / (1024 * 1024)


def backup_file(file_path: str, backup_suffix: str = ".bak") -> str:
    """
    파일을 백업합니다.
    
    Args:
        file_path: 백업할 파일 경로
        backup_suffix: 백업 파일 접미사
        
    Returns:
        백업 파일 경로
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    backup_path = file_path + backup_suffix
    
    # 기존 백업 파일이 있으면 타임스탬프 추가
    if os.path.exists(backup_path):
        timestamp = int(time.time())
        backup_path = f"{file_path}.{timestamp}{backup_suffix}"
    
    import shutil
    shutil.copy2(file_path, backup_path)
    
    return backup_path


class ProgressTracker:
    """진행 상황 추적 클래스"""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()
        self.logger = logging.getLogger(__name__)
    
    def update(self, increment: int = 1) -> None:
        """진행 상황 업데이트"""
        self.current += increment
        
        if self.current % max(1, self.total // 20) == 0 or self.current == self.total:
            self._log_progress()
    
    def _log_progress(self) -> None:
        """진행 상황 로그"""
        elapsed = time.time() - self.start_time
        percentage = (self.current / self.total) * 100
        
        if self.current > 0:
            estimated_total = elapsed * self.total / self.current
            remaining = estimated_total - elapsed
            remaining_str = format_time_duration(remaining)
        else:
            remaining_str = "알 수 없음"
        
        self.logger.info(
            f"{self.description}: {self.current}/{self.total} "
            f"({percentage:.1f}%) - 남은 시간: {remaining_str}"
        )
    
    def finish(self) -> None:
        """완료 로그"""
        elapsed = time.time() - self.start_time
        self.logger.info(
            f"{self.description} 완료: {self.total}개 처리됨 "
            f"(총 소요 시간: {format_time_duration(elapsed)})"
        )