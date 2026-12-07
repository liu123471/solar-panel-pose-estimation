#!/usr/bin/env python3
# -*- coding: utf-8 -*-

print("检查奥比中光SDK安装状态...")

# 方法1: 尝试导入
try:
    import pyorbbecsdk as obsdk
    print("✓ pyorbbecsdk 成功导入")
    
    # 尝试获取版本
    try:
        version = obsdk.__version__
        print(f"  版本: {version}")
    except:
        print("  无法获取版本号")
    
    # 尝试获取SDK信息
    try:
        sdk_version = obsdk.get_version()
        print(f"  SDK版本: {sdk_version}")
    except:
        print("  无法获取SDK版本")
        
except ImportError as e:
    print(f"✗ 无法导入pyorbbecsdk: {e}")
    
    # 方法2: 检查是否安装了包
    try:
        import pkg_resources
        packages = [pkg.key for pkg in pkg_resources.working_set]
        if 'pyorbbecsdk' in packages:
            print("✓ pyorbbecsdk 包已安装但无法导入")
        else:
            print("✗ pyorbbecsdk 包未安装")
    except:
        print("  无法检查已安装包列表")

# 方法3: 检查常见路径
print("\n检查常见安装路径...")
import sys
print(f"Python路径: {sys.executable}")
print(f"Python版本: {sys.version}")
print(f"模块搜索路径: {sys.path[:3]}")  # 只显示前3个