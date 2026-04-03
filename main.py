from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

def main():
    print("heyy ")
    
    information = """
    Cristiano Ronaldo dos Santos Aveiro[a] (born 5 February 1985), nicknamed CR7, is a Portuguese professional footballer who plays as a forward for and captains both Saudi Pro League club Al-Nassr and the Portugal national team. Widely regarded as one of the greatest players in history, he has won numerous individual accolades throughout his career, including five Ballon d'Ors, a record three UEFA Men's Player of the Year Awards, and four European Golden Shoes. He was also named the world's best player five times by FIFA.[note 3] He has won 34 trophies in his career, including five UEFA Champions Leagues and the UEFA European Championship. He holds the records for most goals (140) and assists (42) in the Champions League, goals (14) and assists (8) in the European Championship, and most international appearances (226) and international goals (143). He is the only player to have scored 100 goals with four different clubs. He has made over 1,300 professional career appearances, the most by an outfield player, and has scored over 960 official senior career goals for club and country, making him the top goalscorer of all time.

    Born in Funchal, Madeira, Ronaldo began his career with Sporting CP before signing with Manchester United in 2003. He became a star player at United, where he won three consecutive Premier League titles, the Champions League, and the FIFA Club World Cup. His 2007–08 season earned him his first Ballon d'Or at age 23. In 2009, Ronaldo became the subject of the then-most expensive transfer in history when he joined Real Madrid in a deal worth €94 million (£80 million). At Madrid, he was at the forefront of the club's resurgence as a dominant European force, helping them win four Champions Leagues between 2014 and 2018, including the long-awaited La Décima. He also won two La Liga titles, including the record-breaking 2011–12 season in which Madrid reached 100 points, and became the club's all-time top goalscorer. He won Ballon d'Ors in 2013, 2014, 2016 and 2017, and was runner-up three times to Lionel Messi, his perceived career rival. Following issues with the club hierarchy, Ronaldo signed for Juventus in 2018 in a transfer worth an initial €100 million, where he was pivotal in winning two Serie A titles. In 2021, he returned to United before joining Al-Nassr in 2023.

    Ronaldo made his international debut for Portugal in 2003 at the age of 18 and has earned more than 200 caps, making him history's most-capped male player.[7] He has played in eleven major tournaments. He scored his first international goal in Euro 2004, where he helped Portugal reach the final and subsequently made the team of the tournament. He assumed captaincy of the national team ahead of Euro 2008; and at Euro 2012, he was named in the team of the tournament. Ronaldo led Portugal to their first major tournament title at Euro 2016, being named in the team of the tournament for the third time. In the 2018 World Cup, he had his most prolific World Cup campaign with four goals. He received the Golden Boot as the top scorer of Euro 2020 before playing in his fifth World Cup at the 2022 World Cup. He has won two UEFA Nations Leagues, in 2019 and 2025.

    One of the world's most marketable and famous athletes, Ronaldo was ranked the world's highest-paid athlete by Forbes on five occasions, and the world's most famous athlete by ESPN from 2016 to 2019. Time included him on their list of the 100 most influential people in the world in 2014. He is the most popular sportsperson on social media: he counts over 1 billion total followers across Facebook, Twitter, YouTube and Instagram, making him the first person to achieve that feat. Ronaldo was named in the UEFA Ultimate Team of the Year in 2015, the All-time UEFA Euro XI in 2016, and the Ballon d'Or Dream Team in 2020. In recognition of his record-breaking goalscoring success, he received special awards for Outstanding Career Achievement by FIFA in 2021 and Champions League All-Time Top Scorer by UEFA in 2024.

    Early life
    Cristiano Ronaldo dos Santos Aveiro was born on 5 February 1985 in the São Pedro parish of Funchal, the capital of the Portuguese island of Madeira, and grew up in the nearby parish of Santo António.[8][9] He is the fourth and youngest child of Maria Dolores dos Santos Viveiros Aveiro, who worked as a cook in the hospitality industry and a cleaning woman,[10][11] and José Dinis Aveiro, a municipal gardener at the Junta de Freguesia of Santo António and part-time kit man for football club Andorinha.[12][13][14] His father served in the Portuguese Army during the Portuguese Colonial War and saw combat in Angola, he was traumatized by his experiences as a soldier which led to lifelong struggles with alcoholism.[15] Ronaldo has one older brother, Hugo, and two older sisters, Elma and Liliana Cátia "Kátia".[2] He was named after actor and U.S. President Ronald Reagan, whom his father was a fan of.[16] His mother revealed that she wanted to abort him due to poverty, his father's alcoholism, and having too many children already, but her doctor refused to perform the procedure.[17][18] Ronaldo grew up in an impoverished Catholic home, sharing a room with all his siblings.[19]

    As a child, Ronaldo played for Andorinha from 1992 to 1995,[20] where his father was the kit man,[12] and later spent two years with Nacional. In 1997, aged 12, he went on a three-day trial with Sporting CP, who signed him for a fee of £1,500.[21] He subsequently moved from Madeira to Lisbon to join Sporting CP's youth system.[21] By age 14, while struggling with his school duties and responsibilities in Escola EB2 de Telheiras, his school in the Telheiras area of Lisbon, Ronaldo believed he had the ability to play semi-professionally and agreed with his mother and his tutor at Sporting CP, Leonel Pontes,[22] to cease his education to focus entirely on football.[23][24]

    With a troubled life as a student,[25] and although living in Lisbon area away from his Madeiran family,[26][27] he did not complete schooling beyond the 6th grade.[28][29] While popular with other students at school, he had been expelled after throwing a chair at his teacher, who he said had "disrespected" him.[23] One year later, he was diagnosed with tachycardia, a condition that could have forced him to give up playing football.[30] Ronaldo underwent heart surgery where a laser was used to cauterise multiple cardiac pathways into one, altering his resting heart rate.[31] He was discharged from the hospital hours after the procedure and resumed training a few days later.[32] In 2021, Cristiano Ronaldo's mother, Dolores Aveiro, stated in an interview for Sporting CP's official television channel (Sporting TV) that her son would be a bricklayer if he had not become a professional football player.
    """
    
    summary_template = """
    Given the information {information} about this person, I want to create:
    1. A short summary
    2. 3 key points about the person 
    """
    
    # Using .from_template() correctly initializes the ChatPromptTemplate
    summary_prompt_template = ChatPromptTemplate.from_template(summary_template)
    
    llm = ChatOpenAI(temperature=0.1, model="nvidia/nemotron-3-super-120b-a12b:free")
    
    chain = summary_prompt_template | llm

    # Passing the dictionary containing our input variable
    response = chain.invoke({"information": information})
    
    print("\n--- Summary Generated ---\n")
    print(response.content)

if __name__ == "__main__":
    main()