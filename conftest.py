# -*- coding: utf-8 -*-
"""pytest 根配置：确保仓库根在 import 路径上，便于测试 ``import bandit_lin``。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))