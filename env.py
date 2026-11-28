import cv2 as cv
import numpy as np
import imutils
import math
# from scipy.ndimage import rotate as rotate_image
import random
import time

#
# Mapless Navigation Environment
#
class Environment:
    # constructor
    def __init__(self, map_path='./TrainMapBasic.png', map_size=(800, 800), vehicle_size=(25, 25)):
        # localization
        # degree
        #        0
        #   270     90
        #       180
        self.vehicle_orientation = 0
        self.vehicle_position = (150.0, 45.0) # x, y
        self.vehicle_size = vehicle_size # w, h

        # kinematics related variables
        self.linear_vel = 0
        self.angular_vel = 0
        self.max_linear_vel = 60
        self.max_angular_vel = 45
        self.delta_t = 0.1          # 100 ms

        # map image related variables
        self.map_size = map_size
        self.path = map_path
        # self.org_img = cv.imread(self.path)
        # if (self.org_img == None).all():
        #     print('Image could not read!')
        #     print('Image path:', self.path)
        #     raise Exception('Image could not read!')
        # self.org_img = imutils.resize(self.org_img, width=self.map_size[0], height=self.map_size[1])
        self.org_img = 255 * np.ones((self.map_size[0], self.map_size[1], 3), np.uint8) # np.ones(shape=(self.map_size[0], self.map_size[1], 3))
        for i in range(0, self.map_size[1]):
            # top
            self.org_img[0][i] = 0
            # down
            self.org_img[self.map_size[1] - 1][i] = 0
            # left
            self.org_img[i][0] = 0
            # right
            self.org_img[i][self.map_size[1] - 1] = 0
            
        self.gray_img = cv.cvtColor(self.org_img, cv.COLOR_BGR2GRAY)

        # target
        self.target_position = self.create_target()
        self.target_distance_min = 20
        self.target_distance_max = math.sqrt(self.map_size[0])

        # vehicle position
        self.vehicle_orientation, self.vehicle_position = self.create_vehicle()

        # laser sensor
        self.laser_length = 100     # px
        self.laser_size = 360       # number of laser
        self.laser_degree = 100     # degree
        self.laser_position = ()
        self.laser_render_points = []
        self.laser_render_flag = True

        # calculate rotated vehicle points
        # get default points
        vehicle_points = self.calculate_default_points()
        # calculate rotated points
        self.rotated_points = []
        for p in vehicle_points:
            self.rotated_points.append(self.rotate_point(p))
        # set laser position
        self.laser_position = self.rotated_points[4]

        # previous states
        self.previous_distance = self.get_target_distance()
        self.previous_action = [self.linear_vel, self.angular_vel]

        # action space
        self.action_space = [
            (0.2, -0.75),
            (0.2, -0.35),
            (0.2, 0),
            (0.2, 0.35),
            (0.2, 0.75)
        ]
        self.action_size = len(self.action_space)
        # laser_num + orientation_one_hot + distance
        self.state_size = self.laser_size + 128 + 1

    # resets environment
    def reset(self):
        # reset action
        self.linear_vel = 0
        self.angular_vel = 0
        # map creation
        self.org_img = cv.imread(self.path)
        if (self.org_img == None).all():
            print('Image could not read!')
            print('Image path:', self.path)
            raise Exception('Image could not read!')
        self.org_img = imutils.resize(self.org_img, width=self.map_size[0], height=self.map_size[1])
        # target creation
        self.target_position = self.create_target()
        # vehicle position and orientation creation
        self.vehicle_orientation, self.vehicle_position = self.create_vehicle()

        # calculate rotated vehicle points
        # get default points
        vehicle_points = self.calculate_default_points()
        # calculate rotated points
        self.rotated_points = []
        for p in vehicle_points:
            self.rotated_points.append(self.rotate_point(p))
        # set laser position
        self.laser_position = self.rotated_points[4]

        # previous distance
        state = self.get_observation()
        self.previous_distance = self.get_target_distance()
        self.previous_action = [self.linear_vel, self.angular_vel]

        return state

    # action = (linear_velocity, angular_velocity)
    # linear_velocity = [0.0, 1.0]
    # angular_velocity = [-1.0, 1.0]
    def step(self, action):
        # set new velocities
        self.linear_vel, self.angular_vel = action
        # discrete
        # self.linear_vel, self.angular_vel = self.action_space[action]
        # action = (self.linear_vel, self.angular_vel)
        # apply coefficents
        self.linear_vel *= self.max_linear_vel
        self.angular_vel *= self.max_angular_vel
        # limitations of velocities
        if self.linear_vel > self.max_linear_vel:
            self.linear_vel = self.max_linear_vel
        elif self.linear_vel < -self.max_linear_vel:
            self.linear_vel = -self.max_linear_vel
        if self.angular_vel > self.max_angular_vel:
            self.angular_vel = self.max_angular_vel
        elif self.angular_vel < -self.max_angular_vel:
            self.angular_vel = -self.max_angular_vel
        
        # calculate new position and orientation
        new_x, new_y = self.vehicle_position
        orientation = self.vehicle_orientation
        dy = np.abs(self.linear_vel * np.cos(np.deg2rad(orientation)) * self.delta_t)
        dx = np.abs(self.linear_vel * np.sin(np.deg2rad(orientation)) * self.delta_t)
        if orientation >= 0 and orientation < 90:
            dy *= -1
        elif orientation >= 180 and orientation < 270:
            dx *= -1
        elif orientation >= 270 and orientation < 360:
            dx *= -1
            dy *= -1

        # backwards
        if self.linear_vel < 0:
            dx *= -1
            dy *= -1
        # set new position and orientation
        new_x += dx
        new_y += dy
        self.vehicle_orientation += self.angular_vel * self.delta_t
        self.vehicle_orientation = self.vehicle_orientation % 360
        self.vehicle_position = (new_x, new_y)
        print("orientation: ", self.vehicle_orientation)
        
        # calculate rotated vehicle points
        # get default points
        vehicle_points = self.calculate_default_points()
        # calculate rotated points
        self.rotated_points = []
        for p in vehicle_points:
            self.rotated_points.append(self.rotate_point(p))
        # set laser position
        self.laser_position = self.rotated_points[4]
        
        # distance = self.get_target_distance()
        # # calculate target orientation
        # target_orientation = self.get_target_orientation()
        # # calculate laser sensors
        # lasers = self.get_laser_sensors()
        # for i in range(len(lasers)):
        #     lasers[i] = lasers[i] / self.laser_length

        # calculate reward
        reward, done, targetCaptured = self.calculate_reward()

        # print("Action: v={:.2f} w={:.2f} Orientation: {:.2f} || Target Orientation: {:.2f} || Distance: {:.2f} || Reward: {} || State: {}".format(self.linear_vel, self.angular_vel, orientation, target_orientation, distance, reward, done))
        info = "Action: v = {:.2f} w = {:.2f} || Orientation: {:.2f} || Target Orientation: {:.2f} || Distance: {:.2f} || Reward: {:.2f} || State: {}".format(self.linear_vel, self.angular_vel, orientation, self.get_target_orientation(), self.get_target_distance(), reward, done)
        # print(info)

        # # previous action
        # previous_action = self.previous_action
        # self.previous_action = [action[0], action[1]]
        # # preprocess distance for RL model
        # if distance > self.target_distance_max:
        #     distance = 1.0
        # else:
        #     distance = distance / self.target_distance_max
        # # preprocess target orientation for RL model
        # target_orientation_idx = int((target_orientation/359.0)*127)
        # target_orientation_input = [0] * 128
        # target_orientation_input[target_orientation_idx] = 1
        # # combine model inputs
        # # observation = lasers + target_orientation_input + [distance]
        # observation = lasers + previous_action + target_orientation_input + [distance]

        # observation = self.get_observation()
        # self.previous_action = [action[0], action[1]]
        # print('len observation:', len(observation))

        # returns
        # return observation, reward, done, info, targetCaptured
        return done

    def render(self, laser_vals):
        # render image with vehicle on map
        # get original image
        self.render_image = self.org_img.copy()
        # render target
        # self.render_target()
        # render vehicle
        self.render_vehicle()
        # render laser sensor
        if self.laser_render_flag:
            self.render_laser(laser_vals)
        # render path of the vehicle
        cx, cy = self.vehicle_position
        cv.circle(self.org_img, (int(cx), int(cy)), 1, (255,0,0), 1)
        return self.render_image
    
    def calculate_reward(self):
        # Distance Reward
        reward_distance = self.previous_distance - self.get_target_distance()
        self.previous_distance = self.get_target_distance()
        # Orientation Reward
        reward_orientation = self.get_target_orientation() % 360
        if reward_orientation > 180:
            reward_orientation = 360 - reward_orientation
        reward_orientation = np.deg2rad(reward_orientation)
        # print("Reward Distance: {:.2f} || Reward Orientation: {:.2f}".format(reward_distance, reward_orientation))
        reward = reward_distance * 0.1 - reward_orientation * 0.1
        # Terminal States
        # check collision
        done = self.check_collision()
        target_captured = False
        if done:
            reward = -20.0
        # check target distance
        if self.get_target_distance() < self.target_distance_min:
            done = True
            target_captured = True
            # reward += 150.0
            reward = 200.0 - reward_orientation * 3
        return reward, done, target_captured
    
    def get_observation(self):
        distance = self.get_target_distance()
        # calculate target orientation
        target_orientation = self.get_target_orientation()
        # calculate laser sensors
        lasers = self.get_laser_sensors()
        for i in range(len(lasers)):
            lasers[i] = lasers[i] / self.laser_length

        # previous action
        previous_action = self.previous_action
        # self.previous_action = [action[0], action[1]]
        # preprocess distance for RL model
        if distance > self.target_distance_max:
            distance = 1.0
        else:
            distance = distance / self.target_distance_max
        # preprocess target orientation for RL model
        target_orientation_idx = int((target_orientation/359.0)*127)
        target_orientation_input = [0] * 128
        target_orientation_input[target_orientation_idx] = 1
        # combine model inputs
        observation = lasers + target_orientation_input + [distance]
        # observation = lasers + previous_action + target_orientation_input + [distance]
        observation = np.asarray(observation, dtype=np.float32)
        return observation

    #
    # utils functions
    #

    # render target point
    def render_target(self):
        cv.circle(self.render_image, self.target_position, 10, (0,255,0), 8)

    # render vehicle
    def render_vehicle(self):
        # draw lines of vehicle
        cx, cy = self.vehicle_position
        cv.line(self.render_image, self.rotated_points[0], self.rotated_points[1], (255,0,255), 2)
        cv.line(self.render_image, self.rotated_points[1], self.rotated_points[2], (255,0,255), 2)
        cv.line(self.render_image, self.rotated_points[2], self.rotated_points[3], (255,0,255), 2)
        cv.line(self.render_image, self.rotated_points[3], self.rotated_points[0], (255,0,255), 2)
        cv.line(self.render_image, self.rotated_points[4], (int(cx), int(cy)), (200,0,255), 2)

    # rotates a point according to vehicle center via vehicle orientation
    # returns rotated point
    def rotate_point(self, point):
        a = np.deg2rad(self.vehicle_orientation)
        x1, y1 = point
        x0, y0 = self.vehicle_position
        x2 = ((x1 - x0) * np.cos(a)) - ((y1 - y0) * np.sin(a)) + x0
        y2 = ((x1 - x0) * np.sin(a)) + ((y1 - y0) * np.cos(a)) + y0
        return (int(x2), int(y2))
    
    # calculates skeleton points of vehicle without considering orientation
    def calculate_default_points(self):
        vehicle_points = [
            (int(self.vehicle_position[0] - self.vehicle_size[0]/2), int(self.vehicle_position[1] - self.vehicle_size[1]/2)),
            (int(self.vehicle_position[0] + self.vehicle_size[0]/2), int(self.vehicle_position[1] - self.vehicle_size[1]/2)),
            (int(self.vehicle_position[0] + self.vehicle_size[0]/2), int(self.vehicle_position[1] + self.vehicle_size[1]/2)),
            (int(self.vehicle_position[0] - self.vehicle_size[0]/2), int(self.vehicle_position[1] + self.vehicle_size[1]/2)),
            (int(self.vehicle_position[0]), int(self.vehicle_position[1] - self.vehicle_size[1]/2))
        ]
        return vehicle_points
    
    # randomly creates vehicle poisiton and orientation 
    def create_vehicle(self):
        a = random.randint(0, 360) % 360
        tx = random.randint(int(self.vehicle_size[0] / 2), self.map_size[0] - int(self.vehicle_size[0] / 2))
        ty = random.randint(int(self.vehicle_size[1] / 2), self.map_size[1] - int(self.vehicle_size[1] / 2))
        is_c = self.collision(tx, ty, int(self.vehicle_size[0]), int(self.vehicle_size[1]))
        while is_c:
            tx = random.randint(int(self.vehicle_size[0] / 2), self.map_size[0] - int(self.vehicle_size[0] / 2))
            ty = random.randint(int(self.vehicle_size[1] / 2), self.map_size[1] - int(self.vehicle_size[1] / 2))
            is_c = self.collision(tx, ty, int(self.vehicle_size[0]), int(self.vehicle_size[1]))

        a = 0
        tx = self.map_size[0] / 2
        ty = self.map_size[1] / 2
        return a, (float(tx), float(ty))

    # returns distance of the target
    def get_target_distance(self):
        return np.sqrt(np.square(self.vehicle_position[0] - self.target_position[0]) + np.square(self.vehicle_position[1] - self.target_position[1]))
    
    # randomly creates target position
    def create_target(self):
        target_radius = 5
        tx = random.randint(target_radius, self.map_size[0] - target_radius)
        ty = random.randint(target_radius, self.map_size[1] - target_radius)
        is_c = self.collision(tx, ty, target_radius*2,  target_radius*2)
        while is_c:
            tx = random.randint(target_radius, self.map_size[0] - target_radius)
            ty = random.randint(target_radius, self.map_size[1] - target_radius)
            is_c = self.collision(tx, ty, target_radius*2,  target_radius*2)
        return (tx, ty)

    # check if the vehicle collided with a obstacle
    def check_collision(self):
        cx, cy = self.vehicle_position
        w, h = self.vehicle_size
        cx = int(cx)
        cy = int(cy)

        is_collided = False
        for i in range(cx - int(w / 2), cx + int(w / 2)):
            for j in range(cy - int(h / 2), cy + int(h / 2)):
                if j < 0 or i < 0 or j >= self.map_size[0] or i >= self.map_size[1]:
                    is_collided = True
                    break
                if self.gray_img[j][i] < 255:
                    is_collided = True

        return is_collided
    
    # checks a point is overlapping with a obstacle
    def collision(self, cx, cy, w, h):
        is_collided = False
        for i in range(cx - int(w / 2), cx + int(w / 2)):
            for j in range(cy - int(h / 2), cy + int(h / 2)):
                if self.gray_img[j][i] < 255:
                    is_collided = True

        return is_collided
    
    # return target orientation
    def get_target_orientation(self):
        angle = 0.0
        angle_v2 = 0
        if self.vehicle_position[0] != self.target_position[0]:
            m = (self.vehicle_position[1] - self.target_position[1]) / (self.vehicle_position[0] - self.target_position[0])
            angle = np.rad2deg(np.arctan(m))
            if m < 0:
                angle *= -1
            while angle < 0:
                angle += 360
            angle = angle % 360
            if self.vehicle_position[1] == self.target_position[1]:
                angle = 90

        # left-top
        if self.vehicle_position[0] > self.target_position[0] and self.vehicle_position[1] > self.target_position[1]:
            # print('left-top')
            angle_v2 = 270 + angle
        # right-top
        elif self.vehicle_position[0] < self.target_position[0] and self.vehicle_position[1] > self.target_position[1]:
            # print('rigth-top')
            angle_v2 = 90 - angle
        # right-bottom
        elif self.vehicle_position[0] < self.target_position[0] and self.vehicle_position[1] < self.target_position[1]:
            # print('right-bottom')
            angle_v2 = 90 + angle
        # left-bottom
        elif self.vehicle_position[0] > self.target_position[0] and self.vehicle_position[1] < self.target_position[1]:
            # print('left-bottom')
            angle_v2 = 270 - angle
        # 90 degree
        elif self.vehicle_position[0] < self.target_position[0] and self.vehicle_position[1] == self.target_position[1]:
            angle_v2 = 90.0
        # 270 degree
        elif self.vehicle_position[0] > self.target_position[0] and self.vehicle_position[1] == self.target_position[1]:
            angle_v2 = 270.0
        angle_v2 = angle_v2 % 360

        target_orientation = angle_v2 + (360 - self.vehicle_orientation)
        if target_orientation < 0:
            target_orientation += 360.0
        target_orientation = target_orientation % 360

        return target_orientation
    
    # renders lasers
    def render_laser(self, laser_vals):
        self.get_laser_sensors(laser_vals)
        for p in self.laser_render_points:
            x, y = p
            # vx, vy = self.vehicle_position
            vx, vy = self.laser_position
            cv.line(self.render_image, (int(vx), int(vy)), (int(x), int(y)), (0,0,255), 1)

    # calculates laser sensors    
    def get_laser_sensors(self, laser_lens=[]):
        # get edge point for each laser
        edge_points = self.get_edge_points(laser_lens)
        # print("edge_points: ", edge_points)
        # calculate length of lasers
        # laser_lens = []
        custom_laser = False
        if len(laser_lens):
            custom_laser = True
        if self.laser_render_flag:
            self.laser_render_points = []
        x0 = int(self.laser_position[0])
        y0 = int(self.laser_position[1])
        c = 0
        for p in edge_points:            
            #print("x0, p[0], y0, p[1]: ", c, x0, p[0], y0, p[1])
            c += 1
            points_of_line = self.get_points_bresenham(x0, p[0], y0, p[1])
            #print("last line: ", points_of_line[-1])
            i = 0
            go_on = True
            while go_on and i < len(points_of_line):
                x, y = points_of_line[i]
                x = int(x)
                y = int(y)
                if self.gray_img[y][x] < 255:
                    go_on = False
                else:
                    i += 1
            laser_lens.append(i)
            if self.laser_render_flag:
                if i == len(points_of_line):
                    i = -1 # len(points_of_line) - 1
                if custom_laser:
                    # print("points_of_line: ", len(points_of_line))
                    self.laser_render_points.append(points_of_line[-1])
                else:
                    self.laser_render_points.append(points_of_line[i])

        return laser_lens

    # returns end points of lasers
    def get_edge_points(self, custom_laser_length=[]):
        # print('laser pos:', self.laser_position)
        start_degree = self.vehicle_orientation - (self.laser_degree / 2) + 270
        points = []
        for i in range(self.laser_size):
            degree = start_degree + (self.laser_degree / (self.laser_size-1)) * i
            if len(custom_laser_length) == 0:
                px = int(self.laser_position[0] + np.cos(np.deg2rad(degree)) * self.laser_length)
                py = int(self.laser_position[1] + np.sin(np.deg2rad(degree)) * self.laser_length)
            else:
                px = int(self.laser_position[0] + np.cos(np.deg2rad(degree)) * custom_laser_length[i])
                py = int(self.laser_position[1] + np.sin(np.deg2rad(degree)) * custom_laser_length[i])
            points.append((px, py))

        return points

    # returns all points in a line
    def get_points_bresenham(self, x0, x1, y0, y1):
        rec = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        sx = -1 if x0 > x1 else 1
        sy = -1 if y0 > y1 else 1
        if dx > dy:
            err = dx / 2.0
            while x != x1:
                rec.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy / 2.0
            while y != y1:
                rec.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy
        return rec


    
if __name__ == "__main__":
    env = Environment()
    # env.render()
    # test_action = (0.0, 0.0)
    test_action = 0

    loop_flag = True
    stop_flag = -1
    frame_num = 0
    fps_list = []
    fps_sub_list = []
    while loop_flag:
        start_time = time.time()
        if stop_flag == -1:
            o, r, done, info, targetCaptured = env.step(action=test_action)
            if done:
                env.reset()
        fps = 1.0 / (time.time() - start_time)
        fps_sub_list.append(fps)
        if len(fps_sub_list) == 60:
            sum = 0
            for f in fps_sub_list:
                sum += f
            fps_sub_list.clear()            
            fps = sum / 60
            fps_list.append(fps)
            print("FPS: ", fps)
        # frame_num += 1

        # render
        img = env.render()
        cv.imshow('Render', img)

        # v, w = test_action
        key = cv.waitKey(100)
        if key == ord('q'):
            loop_flag = False
        # elif key == ord('w'):
        #     if v != 1.0:
        #         v += 0.1
        # elif key == ord('s'):
        #     if v != -1.0:
        #         v -= 0.1
        # elif key == ord('d'):
        #     if w != 1.0:
        #         w += 0.1
        # elif key == ord('a'):
        #     if w != -1.0:
        #         w -= 0.1
        elif key == ord('h'):
            stop_flag *= -1
        elif key == ord('r'):
            env.reset()
        # action space
        elif key == ord('0'):
            test_action = 0
        elif key == ord('1'):
            test_action = 1
        elif key == ord('2'):
            test_action = 2
        elif key == ord('3'):
            test_action = 3
        elif key == ord('4'):
            test_action = 4
        # test_action = (v, w)
        # print("Action: {:.2f} {:.2f}".format(test_action[0], test_action[1]))

    sum = 0
    for f in fps_list:
        sum += f
    print("avg fps: ", sum / len(fps_list))