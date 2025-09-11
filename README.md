# Flask-Netflix-Recommendation-System
A flask web-app which can be used to get recommendations for a tv-show/movie, the app recommends a list of media according to the input. It's built on a hybrid recommendation system that combines two powerful techniques to deliver accurate suggestions:

Content-Based Filtering: The system analyzes the metadata of a movie, such as its director, cast, genres, and description, to find other titles with similar characteristics. This is useful for discovering new content that matches a user's preferences based on what they've already enjoyed.

Collaborative Filtering: By analyzing user ratings, the system identifies other users with similar tastes. It then recommends movies that these "look-alike" users have rated highly, helping to uncover hidden gems you might not have found otherwise.

The application features a clean, user-friendly interface where you can:

Get Recommendations: Enter a movie title and a user ID to receive a list of personalized recommendations.

View Details: Click on any recommended title to see its full details, including director, cast, and a description.

Rate Movies: Provide feedback by rating movies, which helps to improve the recommendation model's accuracy over time.

The project's performance is evaluated using key metrics like RMSE, MAE, and Precision@k, ensuring a robust and reliable user experience.


# Screenshot 1 : Main Page 
Here the user can enter their movie of choice, for example I have entered La Casa De Papel a Spanish Netflix original show.
![](Screenshots/screenshot1.PNG)
# Screenshot 2 : Recommendation Page 
Here the user will get recommendations, for example I recieved Elite(another spanish Netflix original) as my top recommendation 
![](Screenshots/screenshot2.PNG)
