import cv2
import numpy as np
import socket
import pickle
import struct

def main():
    # 1. 初始化Socket客户端
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    host_ip = '127.0.0.1'  # 和服务端一致
    port = 9999
    client_socket.connect((host_ip, port))
    print("已连接到摄像头服务端")
    
    # 2. 接收数据并显示
    data = b""
    payload_size = struct.calcsize("L")
    
    try:
        while True:
            # 接收数据长度
            while len(data) < payload_size:
                data += client_socket.recv(4096)
            
            packed_msg_size = data[:payload_size]
            data = data[payload_size:]
            msg_size = struct.unpack("L", packed_msg_size)[0]
            
            # 接收完整图像数据
            while len(data) < msg_size:
                data += client_socket.recv(4096)
            
            frame_data = data[:msg_size]
            data = data[msg_size:]
            
            # 反序列化并显示
            img = pickle.loads(frame_data)
            cv2.imshow("Received Camera Data (Client)", img)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        client_socket.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()